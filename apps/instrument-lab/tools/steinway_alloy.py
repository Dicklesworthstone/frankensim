#!/usr/bin/env python3
"""Build concert and gold board meshes and string scales before solving.

Dimensions, coordinates, bearing regions and winding pattern come from the
same description as the wooden grand. A hollow shank and a rebalanced head
keep the actual reflected inertia felt at the keyboard. The felt coverings,
damper pads and bearings stay compliant. This is a vibrating-parts study.
"""
import argparse
import csv
import json
from math import pi, hypot, isfinite
from pathlib import Path

import numpy as np

from cello_alloy import yellow_gold
from steinway_fingering import SCALE

COURSES = Path(__file__).resolve().parents[3]/"data/instruments/descriptions/piano/concert-courses.tsv"
CONCERT_A = 442.  # Hz
# The maple shank of fs-couple's flexure link [m, m2, m4, kg/m3].
SHANK_LENGTH,HEAD_ARM,SHANK_AREA,SHANK_INERTIA,SHANK_DENSITY = .086,.04,32.38e-6,83.44e-12,560.


def duplex_length(key, length):
    """A short, undamped afterlength in the treble.

    Estimated aliquot positions. Select a harmonic subdivision that
    fits between the bridge pins and the hitch rail. The wrapped and
    tenor afterlengths are assumed muted. Their hitch wires remain.
    """
    if key<67:
        return 0
    return length/next(partial for partial in (2,3,4,6,8) if length/partial<=.1)


def course_setup():
    """Strings, strike point, rear length and tuning of every unison.

    The table names the source of every column. All editions share it, so
    the metal is the only difference between the steel and the gold grand.
    """
    with COURSES.open() as file:
        rows = {int(row["midi"]):row for row in csv.DictReader(
            (line for line in file if not line.startswith("#")),delimiter="\t")}
    if set(rows)!=set(range(21,109)):
        raise ValueError("expected A0 through C8 exactly once")
    for key,row in rows.items():
        cents = row["string_cents"] = [float(c) for c in row["string_cents"].split()]
        if len(cents)!=int(row["strings"]) or not abs(sum(cents))<.002:
            raise ValueError(f"course {key} needs one offset per string, about their mean")
    return rows


def string_setup(row, setup):
    """Write one course's strings into a row of the renderer's scale."""
    key = int(row["midi"])
    entry = setup[key]
    rear = duplex_length(key,float(row["length_m"]))
    if rear:
        rear *= 2**(-float(entry["rear_cents"])/1200)
    row.update(unison=entry["strings"],strike_fraction=entry["strike_fraction"],
               hammer_mass_kg=head_mass(float(row["hammer_mass_kg"])),
               duplex_length_m=rear,
               detune_cents=" ".join(f"{c:g}" for c in entry["string_cents"]) if len(entry["string_cents"])>1 else 0)


def head_mass(listed):
    """Head that makes head and wooden shank weigh the listed hammer mass.

    RT-0425 lists the mass that the string feels. The renderer solves the
    shank as a beam, so its share must not be counted a second time.
    """
    return (listed-SHANK_DENSITY*(SHANK_AREA*SHANK_LENGTH/3+SHANK_INERTIA/SHANK_LENGTH))/(
        1+(HEAD_ARM/SHANK_LENGTH)**2)


def concert_tuning():
    """Tune out from an equal-tempered C4–B4 at concert A = 442 Hz.

    For a simply supported stiff string, partial k has squared frequency
    k² (T + k² B) / M with M = 4 L² μ and B = π² EI / L². In the bass
    compare partial 4 to partial 2 of the next octave up. In the treble
    compare partial 1 to partial 2 of the octave below. Using higher
    partials there would amplify the stiff short wires' inharmonicity.
    These intervals apply to the centre wire before bridge loading.
    Returns the scale's rows, each tension and each first partial.
    """
    with SCALE.open() as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith("#")))
    constants, tension = {}, {}
    for row in rows:
        key = int(row["midi"])
        length = float(row["length_m"])
        constants[key] = (4*length**2*float(row["linear_density_kg_m"]),
                          pi**2*float(row["flexural_rigidity_nm2"])/length**2)
    if len(rows)!=88 or set(constants)!=set(range(21,109)):
        raise ValueError("expected A0 through C8 exactly once")
    for key in range(60,72):
        mass, bend = constants[key]
        tension[key] = mass*(CONCERT_A*2**((key-69)/12))**2-bend
    for keys,step,p,q in ((range(59,20,-1),12,4,2),(range(72,109),-12,1,2)):
        for key in keys:
            mass,bend = constants[key]
            other,stiffness = constants[key+step]
            tension[key] = (q/p)**2*(tension[key+step]+q*q*stiffness)*mass/other-p*p*bend
    if not all(isfinite(t) and t>0 for t in tension.values()):
        raise ValueError("invalid 88-key tension map")
    return rows,tension,{key:((tension[key]+bend)/mass)**.5
                         for key,(mass,bend) in constants.items()}


def concert_scale(destination):
    """Write the steel grand's scale for the renderer."""
    rows,tension,_ = concert_tuning()
    setup = course_setup()
    with destination.open("x") as file:
        file.write(f"# RT-0425 D scale, pinned A4={CONCERT_A}\n")
        writer = csv.DictWriter(file,rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            key = int(row["midi"])
            row["tension_n"] = tension[key]
            string_setup(row,setup)
            writer.writerow(row)


def board_mesh(geometry):
    """Read the same numbered nodes, elements and bearings for both solves and the view."""
    nodes, cells, beams, names, seat, thickness = [],[],[],{},{},[]
    with geometry.open() as f:
        for row in csv.reader(f):
            if not row:
                continue
            match row[0]:
                case "node":
                    if int(row[1])!=len(nodes):
                        raise ValueError("unordered nodes")
                    nodes.append(list(map(float,row[2:])))
                case "triangle":
                    if int(row[1])!=len(cells):
                        raise ValueError("unordered triangles")
                    cells.append(list(map(int,row[2:5])))
                    thickness.append(float(row[5]))
                case "stiffener":
                    # ribbed_panel writes A, I = A h²/12, Saint-Venant J,
                    # and the signed offset. J is not the other bending I.
                    area, inertia = map(float,row[3:5])
                    height = np.sqrt(12*inertia/area)
                    beams.append([int(row[8]),int(row[9]),area/height,
                                  height,float(row[6])])
                case "stiffener-group":
                    for j in row[2:]:
                        names[int(j)] = {"ribs":0,"bridges":1,"cutoff-bar":2}[row[1]]
                case "bridge":
                    key = int(row[1])
                    if key in seat:
                        raise ValueError(f"duplicate seat {key}")
                    seat[key] = (int(row[2]),list(map(float,row[3:6])))
    if set(seat)!=set(range(21,109)):
        raise ValueError("expected 88 bearing positions")
    return np.array(nodes),np.array(cells),beams,names,seat,np.array(thickness)


def bridge_section(fields, top):
    """Seat the string plane on the bridge, keeping the foot on the panel.

    Ege, Boutillon & Rébillat (2013) §1 give 30–40 mm treble heights
    and a further 20–30 mm at the bass bridge. The two estimated levels
    include the half panel thickness above the FE reference plane.
    """
    area, inertia = map(float,fields[3:5])
    height = np.sqrt(12*inertia/area)
    width = area/height
    foot = float(fields[6])-height/2
    height = top-foot
    if not .030 <= height-(top-.038) <= .040:
        raise ValueError("bridge foot outside the Model D panel")
    # Same rectangular section and Saint-Venant approximation as ribbed_panel.
    a,b = sorted((width,height))
    r = a/b
    torsion = b*a**3*(1/3-.21*r*(1-r**4/12))
    fields[3:7] = [width*height,width*height**3/12,torsion,foot+height/2]
    return ",".join(map(str,fields))


def seat_courses(mesh, destination):
    """Give every treble unison its own bearing on the long bridge.

    The reconstruction projects six upper courses to its last node.
    Walk back along the cap from its tip. Preserve each original location
    as soon as the unison and the two rows of pins fit. The same edge
    interpolation sets the load into the board and the sensed motion.
    """
    nodes,cells,beams,names,seat,_ = board_mesh(mesh)
    rails = []
    for i,(a,b,*_) in enumerate(beams):
        if names[i]!=1:
            continue
        if not rails or rails[-1][-1]!=a:
            rails.append([a])
        rails[-1].append(b)
    if len(rails)!=2:
        raise ValueError("expected separate tenor/treble and bass bridges")
    path = max(rails,key=lambda rail: nodes[rail,0].max())
    # The rails start at the same node. Classify their edges, since
    # that node alone cannot identify the first bass segment.
    high = set(zip(path,path[1:]))
    if nodes[path[0],0]>nodes[path[-1],0]:
        path.reverse()
    rail = nodes[path]
    stations = np.r_[0.,np.linalg.norm(np.diff(rail,axis=0),axis=1).cumsum()]
    length = np.diff(stations)
    tangent = np.diff(rail,axis=0)/length[:,None]
    margin, spacing = .010,.013
    limit = stations[-1]-margin
    changes = {}
    for key in range(108,40,-1):
        cell,w = seat[key]
        point = w@nodes[cells[cell]]
        t = np.clip(((point-rail[:-1])*tangent).sum(axis=1),0.,length)
        j = np.linalg.norm(rail[:-1]+t[:,None]*tangent-point,axis=1).argmin()
        u = stations[j]+t[j]
        if limit < 0:
            raise ValueError("short treble bridge")
        if u>limit+1.e-10:
            k = np.searchsorted(stations,limit,side="right")-1
            a,b = path[k:k+2]
            cell = np.flatnonzero(np.any(cells==a,axis=1)&np.any(cells==b,axis=1))[0]
            f = (limit-stations[k])/length[k]
            w = np.where(cells[cell]==a,1-f,np.where(cells[cell]==b,f,0.))
            changes[key] = f"bridge,{key},{cell},"+",".join(format(x,".17e") for x in w)
        limit = min(u,limit)-spacing
    with destination.open("x") as out:
        beam = -1
        for line in mesh.read_text().splitlines():
            if line.startswith("stiffener,"):
                beam += 1
                if names[beam]==1:
                    top = .038 if tuple(beams[beam][:2]) in high else .064
                    line = bridge_section(line.split(","),top)
            if line.startswith("bridge,"):
                line = changes.get(int(line.split(",")[1]),line)
            if changes and line.startswith("source,"):
                line += (f"; treble seats constrained on bridge to {1000*spacing:g} mm minimum"
                         f" spacing and {1000*margin:g} mm end margin (estimated)")
            if line.startswith("source,"):
                line += ("; estimated treble and bass bearing heights 38 and 64 mm"
                         " above panel midplane (Ege et al. 2013)")
            print(line,file=out)


def board(source, out, metal):
    """Keep the mesh and section dimensions, replace constitutive fields."""
    counts = {}
    with out.open("x") as f:
        for line in source.read_text().splitlines():
            fields = line.split(",")
            tag = fields[0]
            if tag == "source":
                fields = ["source","mixed","Model D geometry in 14K yellow gold PX 0314. "
                          "Isotropic elastic proxy. Assembled loss factor assumed."]
            elif tag in ("loss-share","loss-unknown"):
                fields = ["loss-share",fields[1],metal.loss,1,20000,"extrapolate-frequency",
                          "gold-14k-px0314 scenario. Same loss on all strains"]
            elif tag in ("loss-proxy","loss-source-bracket","loss-sensitivity"):
                continue
            elif tag == "triangle":
                if len(fields)!=12:
                    raise ValueError("plate field order changed")
                fields[6:11] = [metal.density,metal.young,metal.young,metal.poisson,metal.shear]
            elif tag == "stiffener":
                if len(fields)!=10:
                    raise ValueError("beam field order changed")
                fields[1:3] = metal.young,metal.shear
                fields[7] = metal.density
            counts[tag] = counts.get(tag,0)+1
            f.write(",".join(map(str,fields))+"\n")
    if (counts.get("radiation-loss")!=1 or counts.get("damping")!=1 or
            counts.get("bridge")!=88 or not counts.get("triangle") or not counts.get("stiffener")):
        raise ValueError("expected a complete resolved grand with total losses")
    return counts


def tube(metal):
    """Same outer section area as the original round stock, 0.25 mm wall.
    Use the beam's actual rotational mass as well as the rigid translation.
    """
    length, head_arm = SHANK_LENGTH,HEAD_ARM
    outer = (SHANK_AREA/pi)**.5
    inner = outer-.00025
    area = pi*(outer**2-inner**2)
    moment = pi/4*(outer**4-inner**4)
    old = SHANK_DENSITY*(SHANK_AREA*length/3 + SHANK_INERTIA/length)
    beam = metal.density*(area*length/3+moment/length)
    trim = (beam-old)/(1+(head_arm/length)**2)
    # Cowper shear correction for an annular cross section.
    nu, a = metal.poisson,(inner/outer)**2
    k = 6*(1+nu)*(1+a)**2/((7+6*nu)*(1+a)**2+(20+12*nu)*a)
    return [area,moment,metal.density,metal.young,metal.shear,k,.5*metal.loss],trim


def wire_geometry():
    source = SCALE.parent/"constructions/steel-copper-wound-rt0425.csv"
    positions = {}
    for row in csv.reader(source.read_text().splitlines()):
        if not row or not row[0].isdigit():
            continue
        key = int(row[0])
        if row[1] == "core":
            positions[key] = [float(row[2]),0.]
        elif row[1] == "wrap" and row[4]=="close":
            positions[key][1] = float(row[3])
        else:
            raise ValueError(f"unexpected section at {key}")
    return positions


def axial_rigidities(gold=None):
    """Give the extension solver the load-bearing area of every core.

    RT-0425 supplies the transverse stiffness and TOTAL line mass. Its
    homogenized density is unsuitable for the area of a wound string.
    Use the same inferred steel cores as the winding reconstruction
    (212 GPa in the core pack, 202 GPa in the plain RT-0425 spans).
    Assume free slip. The close winding travels with the core but carries
    no axial tension. The gold study replaces both metals at fixed radii.

    """
    sections = wire_geometry()
    if sorted(sections) != list(range(21, 109)):
        raise ValueError("incomplete core sections")
    for key, (r, d) in sorted(sections.items()):
        young = gold.young if gold is not None else (212e9 if d else 202e9)
        yield key, young*pi*r*r


def axial_scale(destination, gold=None):
    """Retain waves through 6 kHz and the strain/slope limits and assumed
    damping ratio of the plain-steel study. No mode below that band means
    quasistatic extension, including both moving termination reactions.
    """
    with destination.open("x") as out:
        print("frankensim-piano-string-stretching-v1", file=out)
        print("# Slipping wraps. Core EA [N], slope limit, Hz, mode cap, zeta, strain limit.", file=out)
        for key, ea in axial_rigidities(gold):
            print("waves", key, ea, .2, 6000, 32, .01, .01, sep=",", file=out)


def section(metal, radius, wrap, length, f):
    """Slipping single-layer winding adds helical mass, no bending EI."""
    axial_area = pi*radius**2
    helical_area = pi*wrap/4*hypot(2*pi*(radius+wrap/2),wrap)
    mu = metal.density*(axial_area+helical_area)
    rigidity = metal.young*pi*radius**4/4
    tension = mu*(2*length*f)**2-rigidity*(pi/length)**2
    return mu,rigidity,tension,tension/axial_area


def octave_scale(destination, metal, trim):
    """Write the alloy grand's scale, every course an octave under steel's.

    The wires keep their radii and lengths, so the pitch needs less stress
    than the metal can bear. Returns the courses over proof at concert
    pitch, each course's greatest stress and the rows of the stress table.
    """
    sections = wire_geometry()
    setup = course_setup()
    pitch = concert_tuning()[2]
    over = []
    extremes = []
    stress = []
    with SCALE.open() as scale, destination.open("x") as file:
        reader = csv.DictReader(line for line in scale if not line.startswith("#"))
        writer = csv.DictWriter(file,reader.fieldnames,lineterminator="\n")
        writer.writeheader()
        for row in reader:
            key = int(row["midi"])
            f = pitch[key]
            length = float(row["length_m"])
            r,d = sections[key]
            string_setup(row,setup)
            # The sharpest member has the greatest tension.
            cents = max(setup[key]["string_cents"])
            high = f*2**(cents/1200)
            hot = section(metal,r,d,length,high)[3]
            if hot>=metal.proof:
                over.append(key)
            mu,ei,t,_ = section(metal,r,d,length,f*.5)
            peak = section(metal,r,d,length,high*.5)[3]
            m = float(row["hammer_mass_kg"])-trim
            if not (t>0 and peak<min(metal.proof,metal.ultimate) and m>0):
                raise ValueError(f"unbuildable course at {key}")
            row.update(tension_n=t,linear_density_kg_m=mu,flexural_rigidity_nm2=ei,hammer_mass_kg=m)
            extremes.append(peak)
            stress.append([key,hot,peak,t])
            writer.writerow(row)
    return over,extremes,stress


def build(mesh,out):
    out.mkdir(parents=True,exist_ok=False)
    gold = yellow_gold()
    seat_courses(mesh,out/"concert.fsb")
    geometry = board(out/"concert.fsb",out/"gold.fsb",gold)
    beam,trim = tube(gold)
    with (out/"beam.txt").open("x") as f:
        f.write(" ".join(map(str,beam))+"\n")
    axial_scale(out/"concert.fspx")
    axial_scale(out/"gold.fspx", gold)
    over,extremes,stress = octave_scale(out/"gold.csv",gold,trim)
    record = dict(mesh=geometry,beam=beam,headTrimKg=trim,proofPa=gold.proof,
                  nominalOverProof=over,operatingAHz=220,maxStressPa=max(extremes),
                  stressTable=stress)
    with (out/"alloy.json").open("x") as f:
        json.dump(record,f,indent=2)
    print("Over proof at concert pitch",len(over),"of",len(stress),
          "maximum stress at A=220",round(max(extremes)/1e6,2),"MPa",
          "head trim",round(1000*trim,4),"g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    build(args.mesh,args.out)
    concert_scale(args.out/"concert.csv")
