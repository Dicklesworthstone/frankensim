"""Project an Esteso shell onto real mass-normalised mechanical ports.
Development-only assembly. Inputs are measured plan, cards and player intentions.
The browser and offline renderer both advance the Rust bank, including the air.
"""
from dataclasses import replace
from pathlib import Path
import json
import sys
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from elastic_alloy import axial_load, distributed_mass, yellow_gold
from elastic_section import circular_torsion, winding_pitch
from enclosed_fluid import CAVITY_LIMIT
from radiating_surface import components, geometry
from panel_cavity import boundary, reduce_cavity
from room_boundary import diffuse_wall, receiver_images
from modal_arrivals import arrivals, reflected
from orthotropic_panel import Sheet, SheetPatch, Rail, Collar, reduce_panel, section_integral
from guitar_player import OPEN, EXTRA, performance
from guitar_hands import LENGTH, SCALE, SETUP

RATE = 48_000
DATA = Path(__file__).resolve().parents[3]/"data"
PLAN = DATA/"instruments/geometry/guitar-esteso-1964-zimmer2024"
MESH = PLAN/"shell-assembly-h12-bridge-plan-drawn.tsv"
CARDS = DATA/"instruments/descriptions/guitar"
MEASURED = SETUP["measured_mm"]
SLOTS = SETUP["assumed_mm"]
# Extrapolated fret plane at the saddle, referred to the outside of the top.
def bridge_clearance(nut, octave):
    return nut + (octave - nut) * (2 * LENGTH / SCALE)

DATUM = .001*(MEASURED["string_over_top"]-bridge_clearance(
    SLOTS["bass_nut_clearance"],MEASURED["bass_action_12"]))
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
    return {k:(m,h,x[:,:3].copy(),t) for k,m,h,x,t,_ in components(MESH.read_bytes())}

# La Bella 10MT, published gauges (mm) and loads (kgf) for the
# four re-entrant basses. Borrow wound-core bending and loss from the
# nearest documented construction. Scale EI as d^4 at fixed core ratio.
BASSES = [(1.32,6.12,'e2'),(.89,7.82,'a2'),(1.02,7.90,'a2'),(1.07,7.52,'e2')]

# The same EJ46C set as wound-basses.tsv. Woodhouse (2004), corrected
# Table I in https://euphonics.org/wp-content/uploads/2022/03/Guitar_II.pdf
# Linear mass (kg/m), measured EI (N m²), fitted loss terms eta_B,
# eta_F and eta_A (/s). Use the existing EJ45 radii as gauge proxies.
TREBLES = {
    'g3': (.00090, .000310, .020, .00014, 1.7),
    'b3': (.00052, .000160, .020, .00040, 1.2),
    'e4': (.00038, .000130, .024, .00040, 1.5),
}

# The recording sits about 15 cents above the A440 interpretation in
# each statement. This is a performance choice, not an attribution to
# the original tuning fork. The manual instrument stays at concert A.
SCORE_A = 444.
CONCERT_A = 440.

def wires(gold,extended=False,reference=CONCERT_A):
    result=[]
    wound=scalars(CARDS/"wound-basses.tsv")
    tags=["e2","a2","d3","g3","b3","e4"]
    if extended:
        tags.extend(b[2] for b in BASSES)
    length=.001*LENGTH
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
                # The maker's nominal load always refers to standard
                # pitch. Retuning must preserve the mass of the wire.
                nominal=.001*SCALE
                mu=distributed_mass(nominal,kg*9.80665,ei,2*nominal*CONCERT_A*2**((note-69)/12))
        else:
            mu,ei,eta,loss,drag=TREBLES[tag]
            row=next(l.split() for l in (CARDS/f'esteso-{tag}.material-strings').read_text().splitlines() if l.startswith('string '))
            diameter=2*float(row[3])
        frequency=reference*2**((note-69)/12)
        if gold:
            _,tension,mu,ei,*_=METAL.tensioned_rod(length,diameter,frequency,0)
            eta,loss,drag=METAL.loss,0,0
        else:
            tension=axial_load(length,mu,ei,2*length*frequency)
        # Mores g20/g40, underside at the octave. Retain the old nut
        # slots to the nearest micron. Assume a fall towards I and
        # carry the VI setup across the four extra basses.
        low=1-i/5 if i<6 else 1.
        nut=.001*((1-low)*SLOTS["treble_nut_clearance"]+low*SLOTS["bass_nut_clearance"])
        octave=.001*((1-low)*SLOTS["treble_action_12"]+low*MEASURED["bass_action_12"])
        result.append([length,tension,mu,ei,eta,loss,drag,diameter,nut,bridge_clearance(nut,octave)])
    return result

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
    return section_integral((edge,side,centre,side,edge),.003)

def saddle_profile(stations):
    """Slot floor from the bridge section. Round over the 2.4 mm cap,
    cutting a shallow seat for each wire at its declared action.
    """
    rows=np.array(wires(False,len(stations)>6))[stations.argsort()]
    centres=np.sort(stations)
    radii=rows[:,7]/2
    span=np.ptp(stations)+.0205
    y=np.r_[-span/2,(centres[:,None]+radii[:,None]*np.arange(-9,10)/7).ravel(),span/2]
    z=DATUM+np.interp(y,centres,rows[:,9])
    gap=(y[:,None]-centres)/radii
    groove=radii*(1-np.sqrt(np.maximum(0.,1-gap**2)))
    crest=z+np.minimum(.00012,groove.min(axis=1))
    arc=[[0,0],[0,.74],[.03,.83],[.13,.91],[.24,.96],[.38,.991],[.5,1],
         [.62,.991],[.76,.96],[.87,.91],[.97,.83],[1,.74],[1,0]]
    return dict(width=.0024,floor=.00341,arc=arc,crest=np.c_[y,crest].tolist())


def saddle_payload(stations,gold):
    """Dry insert follows the foot in translation. No glued composite action.
    Integrate the drawn section between successive cuts along the crest.
    """
    cap=saddle_profile(stations)
    u,v=np.array(cap['arc']).T
    y,z=np.array(cap['crest']).T
    section=cap['width']*np.diff(u)@(v[1:]+v[:-1])/2
    density=METAL.density if gold else 1900.
    # Two Gauss points per interval for the linearly varying height.
    a=(1+np.array([-1.,1.])/np.sqrt(3))/2
    nodes=y[:-1,None]+a*np.diff(y)[:,None]
    h=z[:-1,None]-cap['floor']+a*np.diff(z)[:,None]
    kg=density*section*h*np.diff(y)[:,None]/2
    return np.c_[np.full(nodes.size,SADDLE),nodes.ravel(),kg.ravel()]


def backing(sheet,rails):
    """The transmitted-light photographs show two flat cross-grain
    seam strips interrupted by the patch that runs under the bridge.
    Interpret h at the seam as including the thickness of the plate.
    """
    dims=SETUP["reinforcement_mm"]
    def flat(key):
        h=.001*dims[key]
        return lambda l,w: section_integral([(l,w*h,w*h**3/12)],.003)
    v=sheet.viscosity
    cross=replace(sheet,longitudinal=sheet.transverse,transverse=sheet.longitudinal,
                  poisson=sheet.poisson*sheet.transverse/sheet.longitudinal,
                  viscosity=(v[1],v[0],v[2],v[3]) if v is not None else None)
    for i,member in enumerate(rails):
        if member.label.startswith("brace-axis-strip"):
            rails[i]=replace(member,sheet=cross,broad=True,profile=flat("joint_thickness"))
    xy=.001*np.array([dims["bridge_start"],dims["bridge_end"]])
    rails.append(Rail("brace-bridge-back",sheet,np.c_[xy,[0.,0.]],None,
                      .001*dims["bridge_width"],-1,6,True,flat("bridge_thickness")))


def plate(parts,front,gold,degree,stations=STATIONS,membrane=14):
    """Zimmer plan, spruce proxy for both linings, printed thickness in mm."""
    tags=woods()
    def stock(key):
        if gold:
            return Sheet(METAL.density,METAL.young,METAL.young,METAL.poisson,METAL.shear)
        card=tags[key]
        return Sheet(*(card[k] for k in ('density','young_modulus_1','young_modulus_2',
                                        'poisson_ratio_12','shear_modulus_12')),
                     tuple(card['plane_stress_viscosity_'+k] for k in ('11','22','12','66')))
    face='top' if front else 'back'
    tag,h,xyz,faces=parts[face]
    samples=np.loadtxt(PLAN/(face+'-thickness.tsv'),skiprows=2,usecols=(1,2,3))*.001
    rib,rh,*_=parts['rib-bass']
    width,depth=(.009,.013) if front else (.003,.012)
    collar=Collar(stock(rib),rh,stock('spruce').density,width,depth,
                  lambda x: .5*(.094025+.0555805*x-.0928165*x*x)-h-depth,
                  lambda points: np.linalg.norm(points-MOUTH[:2],axis=1)>.055)
    rails=[]
    for name,(wood,breadth,pts,tri) in parts.items():
        if not (name.startswith('brace-') or name=='bridge' if front else name.startswith('bar-')):
            continue
        pad=name=='bridge'
        # 28 mm measured footprint. Retain the original section approximation
        # for the reviewed modal bank, including its reference loss model.
        rails.append(Rail(name,stock(wood),pts,tri,.028 if pad else breadth,
                          1 if pad else -1,6 if pad else 3,pad,
                          (lambda l,b: bridge_sections(l,b,stations)) if pad else None,
                          torsion_series=False))
    ports=np.c_[np.full(len(stations),SADDLE),stations]
    lever=None
    patches=[]
    if front:
        backing(stock(tag),rails)
        dims=SETUP["reinforcement_mm"]
        patches.append(SheetPatch.annulus(stock(tag),MOUTH[:2],
                                         .001*dims["ring_inner_radius"],
                                         .001*dims["ring_outer_radius"],
                                         .001*dims["ring_thickness"],-1,
                                         radial=6,segments=72))
        # A transverse or axial force acts at the wire centre, relative
        # to the plate midsurface. The separate insert affects inertia.
        gauge=LinearNDInterpolator(samples[:,:2],samples[:,2])(ports)
        rows=np.array(wires(gold,len(stations)>6))
        lever=(DATUM+rows[:,9]+.5*(rows[:,7]+gauge))[:,None]
        if not np.all(np.isfinite(lever)&(lever>0)):
            raise ValueError("Saddle outside the surveyed thickness field")
    film=None
    if not gold:
        # Stephens (2015), Tables 3–6, applied thickness on spruce
        # strips. Treat sealer and top coat as one spirit varnish.
        varnish=scalars(DATA/"matdb/seed-v1/varnish-spirit-shellac-lammlein2021-s1/properties.tsv")
        coat=Sheet.zener(varnish,.30,1000,tags[tag]["constant_loss_reference_omega"])
        gauge=np.full(len(xyz),84e-6)
        if front:
            bridge=parts['bridge'][2]
            footprint=(abs(xyz[:,0]-bridge[0,0])<=.014)&(abs(xyz[:,1])<=np.ptp(bridge[:,1])/2)
            gauge[footprint]=0.
        film=coat,gauge
    return reduce_panel(xyz,faces,samples,stock(tag),collar,rails,film=film,patches=patches,
                        payload=saddle_payload(stations,gold) if front else None,
                        centre=(.245,0.),radii=(.246,.185),degree=degree,membrane=membrane,
                        retained=155,port_xy=ports,
                        lever_y=-lever if front else 0.,height_x=lever,
                        curvature_y=0. if front else .004/.183**2,
                        slope_x=None if front else lambda x: .0555805-.185633*x)

def enclosure(parts,back):
    """Measured outline and depth profile. A 4 mm camber at the 366 mm back bar."""
    panels=[]
    for name,nodes,faces,outside in geometry(MESH.read_bytes()):
        if not outside:
            continue
        if name=='back':
            nodes[:,:3]=back.xyz
        if name.startswith('rib-'):
            x,y,z=nodes[:,:3].T
            floor=-.094025-.0555805*x+.0928165*x*x
            arch=.004/.183**2*(y*y-np.average(back.xyz[:,1]**2,weights=back.weights))
            top_h,bottom_h=parts['top'][1],parts['back'][1]
            fraction=(-top_h/2-z)/(-floor-top_h-bottom_h)
            z[:]=fraction*(floor+arch+(top_h+bottom_h)/2)
        panels.append((nodes,faces))
    grid=np.mgrid[0:.49:.035,-.18:.18:.035].reshape(2,-1).T
    grid=grid[cKDTree(back.xyz[:,:2]).query(grid)[0]<.012]
    poles=np.vstack([np.column_stack([grid,np.full(len(grid),h)]) for h in (-.032,-.064)])
    return boundary(panels,back,MOUTH,R,poles,clearance=.028,cutoff=CAVITY_LIMIT)


def axial_rigidity(rows, gold):
    """EA in N, from the first longitudinal frequency at full scale.

    Carruth, String Theory, chart 9. Apply the Pro Arte hard-tension
    measurements at our nominal scale. For the four additional La Bella
    basses, use the nearer La Bella 2001 construction scaled by area.
    The metal experiment has a homogeneous circular section.
    """
    if gold:
        return [16*w[3]/w[7]**2 for w in rows]
    measured = (629,818,1070,1816,2027,2466)
    # The test length belongs to the measurement. Moving a saddle
    # changes the length of the span without changing its material.
    nominal=.001*SCALE
    axial = [w[2]*(2*nominal*f)**2 for w,f in zip(rows,measured)]
    for wire,j in zip(rows[6:],(0,1,1,0)):
        proxy = rows[j]
        frequency = (596,780)[j]
        axial.append(proxy[2]*(2*nominal*frequency*wire[7]/proxy[7])**2)
    return axial

def winding(rows,gold):
    # Nylon-filled core and copper wrap. Assume a tight lay and omit
    # the plating. Use this pitch for both friction and the visible helix.
    return [0. if gold or 3<=i<6 else winding_pitch(w[7],w[2],1150.,8900.)
            for i,w in enumerate(rows)]


def assemble(parts,gold,degree,extended=False):
    stations=WIDE if extended else STATIONS
    top,back=(plate(parts,face,gold,degree,stations) for face in [True,False])
    reference=None
    if not gold:
        references={c['constant_loss_reference_omega'] for c in woods().values()}
        if len(references)!=1:
            raise ValueError("Inconsistent material loss references")
        reference=references.pop()
    # The shell cards above 2 kHz are an extrapolation. Retain the lowest
    # 24 poles and 72 further modes visible at the saddle contacts.
    origin=np.array([SADDLE,0.,0.])
    cavity=enclosure(parts,back)
    result=reduce_cavity([top,back],cavity,volume=VOLUME,depth=parts['top'][1],
                         origin=origin,receivers=[],rate=RATE,
                         low_modes=24,retained=96,upper_hz=5500,visible=16,
                         structural_loss=METAL.loss if gold else None,loss_reference=reference)
    coeff=np.stack([result.omega,result.damping,*result.mobility,result.compression,result.piston])
    model=(coeff[:-2].T,cavity.xyz-origin,result.flux,None,cavity.exterior)
    paths=[[(np.array([0,np.sin(a),np.cos(a)]),1.)] for a in np.deg2rad([-45,0,45])]
    spaces=[([4.8,5.6,3.1],[2.1,1.9,1.12],[(.55,.52),(.48,.7),(.12,.65)],18,3328),
            ([7.5,9.2,4.8],[3.55,3.1,1.12],[(.23,.23),(.25,.42),(.12,.24)],20,7136)]
    # Retain the first two orders for the timing plot and the unchanged
    # direct-probe projection basis. Only the three direct paths play here.
    paths.extend(images(*spec[:3]) for spec in spaces)
    budget=[(512,480)]*3+[(2048,0),(3072,0)]
    field=arrivals(model,paths,budget,rank=8,rate=RATE,fluid=cavity.fluid)
    field['early']=[r[0] for r in field['rays'][3:]]
    field['rays']=field['rays'][:3]
    rooms=[]
    for size,source,absorption,order,ticks in spaces:
        point=np.asarray(source)
        cells,delta=receiver_images(size,point,point+[0,1,0],order,direct=False)
        walls=[[diffuse_wall(a) for a in face] for face in absorption]
        rooms.append((cells,delta,delta[:,[0,2,1]]*[1,-1,1],walls,ticks))
    field['reflected']=reflected(model,rooms,RATE,cavity.fluid,humidity=.50,rank=6)
    w=result.omega
    print('gold' if gold else 'wood', 'first poles Hz',np.round(w[:10]/(2*np.pi),1),'upper Hz',round(w[-1]/(2*np.pi)))
    rows=wires(gold,extended,SCORE_A)
    # Equivalent solid circular rod for the wound lines. Assume nu=.40
    # for nylon. We have measured EI, no torsion tests of these strings.
    torsion=[circular_torsion(row[3],METAL.poisson if gold else .40) for row in rows]
    # Use the material loss angle for bending as an estimate for stretch.
    return dict(wires=rows,concert=wires(gold,extended),torsion=torsion,
                axial=axial_rigidity(rows,gold),longitudinal=[row[4] for row in rows],
                winding=winding(rows,gold),running=.5,routed=True,scale=.001*SCALE,
                modes=coeff.T.tolist(),
                air=np.rint(result.pressure.T).astype(int).tolist(),arrivals=field,
                shapes=np.round(result.shapes.T,5).tolist(),bars=top.members+back.members)


def images(size, source, absorption):
    # Reflect the receiver so every departure direction is in the
    # original instrument frame. Across the strings points down in
    # the room. The soundboard normal points toward the centre seat.
    source=np.asarray(source)
    cells,rays=receiver_images(size,source,source+[0,1,0],2,direct=False)
    hits=np.abs(cells)
    low=(hits+(cells<0))//2
    a,b=np.sqrt(1-np.asarray(absorption)).T
    weight=np.prod(a**low*b**(hits-low),axis=1)
    return list(zip(rays[:,[0,2,1]]*[1,-1,1],weight))

def build(degree=25):
    parts=instrument()
    _,_,x,t=parts['top']
    # The first perimeter is the outer boundary, in order in this source.
    return dict(player=performance(),wood=assemble(parts,False,degree),gold=assemble(parts,True,degree),
                insert=saddle_profile(STATIONS),
                ten=dict(player=performance(True),stations=WIDE.tolist(),insert=saddle_profile(WIDE),
                         wood=assemble(parts,False,degree,True),gold=assemble(parts,True,degree,True)),
                vertices=x[:,:2].tolist(),faces=t.tolist(),outline=x[:133,:2].tolist(),
                saddle=SADDLE,stations=STATIONS.tolist(),mouth=[*MOUTH[:2],R],rate=RATE)

if __name__=='__main__':
    assembly=build()
    with Path(sys.argv[1]).open('x') as out:
        json.dump(assembly,out,allow_nan=False,separators=(',',':'))
