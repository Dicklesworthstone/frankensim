//! Common-refinement integration for two independently triangulated planar
//! contact traces. No volume remeshing, node welding, nearest-node matching,
//! temperature averaging or penalty approximation to perfect contact.
//!
//! Integrate `(Ta-Tb)(va-vb)/R` on the triangle intersections. Each overlap
//! triangle has three positive degree-two quadrature weights; both P1 bases
//! are evaluated at the SAME physical points. In exact arithmetic this gives
//! a symmetric positive-semidefinite contact operator with a constant null
//! mode and equal/opposite heat. Floating-point geometry/coverage tests are
//! explicitly tolerance-based, not certified intersection predicates.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use fs_exec::Cx;
use fs_sparse::Coo;
use crate::{ConductionError, ConductionMesh, ThermalBoundary};
use super::{InterfaceFlux, InterfaceResistance};

mod matching;

/// Explicit geometry/work policy for one planar contact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonmatchingOptions {
    /// Maximum distance of any trace vertex from side A's reference plane, m.
    /// May be zero; may not exceed one millionth of the surface coordinate span.
    pub plane_tolerance_m: f64,
    /// Relative per-face coverage/overlap tolerance, in `(0, 1e-6]`.
    pub coverage_relative_tolerance: f64,
    /// Pair tests, including both same-side disjointness checks.
    pub max_pair_tests: usize,
    /// Maximum retained common-refinement triangles, not volume elements.
    pub max_overlap_triangles: usize,
}

impl NonmatchingOptions {
    /// Finite tolerances in their admitted ranges and budgets that are not zero.
    fn admitted(&self) -> bool {
        self.plane_tolerance_m.is_finite()
            && self.plane_tolerance_m >= 0.0
            && self.coverage_relative_tolerance.is_finite()
            && self.coverage_relative_tolerance > 0.0
            && self.coverage_relative_tolerance <= 1e-6
            && self.max_pair_tests != 0
            && self.max_overlap_triangles != 0
    }
}

/// Explicit resistive planar interface. Face slots belong to the
/// supplied conduction mesh; A and B remain independent nodal traces.
#[derive(Debug, Clone, PartialEq)]
pub struct NonmatchingSurface {
    pub(super) name: String,
    pub(super) side_a: Vec<usize>,
    pub(super) side_b: Vec<usize>,
    resistances: ResistanceField,
    options: NonmatchingOptions,
    pub(super) allow_partial_overlap: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum ResistanceField {
    Uniform(InterfaceResistance),
    /// Canonical A-face order, retaining each original source query.
    Mapped(Vec<(usize, InterfaceResistance)>),
}
impl ResistanceField {
    fn at(&self, face_index: usize) -> &InterfaceResistance {
        match self { Self::Uniform(value) => value, Self::Mapped(values) => &values[face_index].1 }
    }
    fn representative(&self) -> &InterfaceResistance { self.at(0) }
    fn mapped(&self) -> bool { matches!(self, Self::Mapped(_)) }
    fn sources(&self) -> Option<&[(usize, InterfaceResistance)]> {
        match self { Self::Uniform(_) => None, Self::Mapped(values) => Some(values) }
    }
    fn uniform_conductance(&self) -> Option<f64> {
        let first = self.representative().value_m2_k_per_w();
        match self {
            Self::Uniform(_) => Some(1.0 / first),
            Self::Mapped(values) if values.iter().all(|(_, r)| r.value_m2_k_per_w().to_bits() == first.to_bits()) => Some(1.0 / first),
            Self::Mapped(_) => None,
        }
    }
}
impl NonmatchingSurface {
    /// Declare both complete tessellations and a card-backed constant R''.
    /// Geometry, coverage and resource admission occur during binding.
    pub fn new(name: impl Into<String>, mut side_a: Vec<usize>, mut side_b: Vec<usize>,
        resistance: InterfaceResistance, options: NonmatchingOptions) -> Result<Self, ConductionError> {
        let name = name.into();
        if name.trim().is_empty() || side_a.is_empty() || side_b.is_empty() {
            return Err(error(&name, "name and both contact face sets must be nonempty"));
        }
        side_a.sort_unstable(); side_b.sort_unstable();
        if side_a.windows(2).chain(side_b.windows(2)).any(|p| p[0] == p[1])
            || side_a.iter().any(|i| side_b.binary_search(i).is_ok()) {
            return Err(error(&name, "each boundary face must have exactly one side/owner"));
        }
        if !options.admitted() {
            return Err(error(&name, "invalid explicit nonmatching geometry or work policy"));
        }
        let density = 1.0 / resistance.value_m2_k_per_w();
        if !density.is_finite() || density <= 0.0 {
            return Err(error(&name, "contact conductance density is not representable"));
        }
        Ok(Self { name, side_a, side_b, resistances: ResistanceField::Uniform(resistance), options, allow_partial_overlap: false })
    }

    /// Declare a planar resistive contact between two opposing coplanar traces
    /// whose footprints overlap partially (for example, a smaller package or
    /// display mounted flush on a larger PCB or housing face).
    ///
    /// Keeps every coplanarity, opposing-normal, distinct-node, same-side
    /// disjointness, and single-coverage (`overlap <= face.area * (1 + tol)`)
    /// check of [`Self::new`], and refuses zero total overlap. Common-refinement
    /// quadrature integrates `(T_a - T_b)(v_a - v_b) / R''` strictly over the
    /// exact triangle-triangle overlap polygons, preserving matrix symmetry,
    /// constant null mode, and exact heat conservation `Q_a + Q_b = 0`.
    /// Uncovered portions of partially overlapping faces remain adiabatic (no
    /// unstated external boundary law is invented).
    pub fn new_partial_overlap(
        name: impl Into<String>,
        side_a: Vec<usize>,
        side_b: Vec<usize>,
        resistance: InterfaceResistance,
        options: NonmatchingOptions,
    ) -> Result<Self, ConductionError> {
        let mut surface = Self::new(name, side_a, side_b, resistance, options)?;
        surface.allow_partial_overlap = true;
        Ok(surface)
    }

    /// Bind one source-backed resistance to every explicitly named A face.
    /// Each value is constant on that face and inherited by all of its common-
    /// refinement triangles; the independent B tessellation does not resample
    /// or average the map. Entries may arrive in any order but must cover A
    /// exactly once. As with matching maps, all entries retain one card identity.
    ///
    /// The eventual aggregate flux receipt represents the first canonical A
    /// face, not an averaged source claim. All original per-face receipts remain
    /// available through `ThermalInterfaces::nonmatching_face_resistance_sources`.
    pub fn new_mapped(name: impl Into<String>, side_a: Vec<usize>, side_b: Vec<usize>,
        mut resistances: Vec<(usize, InterfaceResistance)>, options: NonmatchingOptions)
        -> Result<Self, ConductionError> {
        let name = name.into();
        resistances.sort_by_key(|(face, _)| *face);
        let representative = resistances.first().ok_or_else(|| error(&name,"a resistance map must cover every A face"))?.1.clone();
        let mut surface = Self::new(name, side_a, side_b, representative, options)?;
        if resistances.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(error(&surface.name,"a mapped A face appears more than once"));
        }
        if resistances.len() != surface.side_a.len()
            || resistances.iter().zip(&surface.side_a).any(|((face,_),expected)| face != expected) {
            return Err(error(&surface.name,"a resistance map must name every declared A face and no other face"));
        }
        let identity = resistances[0].1.card_identity();
        for (_, resistance) in &resistances {
            if resistance.card_identity() != identity {
                return Err(error(&surface.name,"a resistance map varies values, not card identity; declare separate interfaces for distinct cards"));
            }
            let conductance = 1.0 / resistance.value_m2_k_per_w();
            if !conductance.is_finite() || conductance <= 0.0 {
                return Err(error(&surface.name,"mapped contact conductance density is not representable"));
            }
        }
        surface.resistances = ResistanceField::Mapped(resistances);
        Ok(surface)
    }

    pub(super) fn is_mapped(&self) -> bool { self.resistances.mapped() }
    pub(super) fn resistance_for_face(&self, face: usize) -> Option<&InterfaceResistance> {
        self.side_a.binary_search(&face).ok().map(|index| self.resistances.at(index))
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Face {
    slot: usize,
    vertices: [usize; 3],
    points: [[f64; 3]; 3],
    normal: [f64; 3],
    area: f64,
}
impl Face {
    fn read(mesh: &ConductionMesh, boundary: &ThermalBoundary, slot: usize,
        name: &str) -> Result<Self, ConductionError> {
        let face = mesh.boundary().get(slot).ok_or_else(|| error(name, "contact face slot is outside the mesh"))?;
        if boundary.condition_for(slot).is_some() {
            return Err(error(name, "a contact trace also carries an external boundary condition"));
        }
        Ok(Self { slot, vertices: face.vertices.map(|i| i as usize),
            points: face.vertices.map(|i| mesh.positions()[i as usize]),
            normal: face.outward_normal, area: face.area })
    }
    fn same_bits(&self, other: &Self) -> bool {
        self.slot == other.slot && self.vertices == other.vertices
            && self.area.to_bits() == other.area.to_bits()
            && self.points.iter().flatten().chain(&self.normal)
                .zip(other.points.iter().flatten().chain(&other.normal))
                .all(|(a,b)| a.to_bits() == b.to_bits())
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Stencil {
    pair: super::InterfaceFacePair,
    vertices: [usize; 6],
    /// Index of the original A face in its retained resistance map.
    resistance_index: usize,
    /// Signed A-minus-B basis evaluations at three degree-two quadrature points.
    basis: [[f64; 6]; 3],
    weight_m2: f64,
    /// Exact matching pairs stay on the unchanged matching assembly path.
    delegated: bool,
}
impl Stencil {
    fn jump(&self, values: &[f64], q: &[f64; 6]) -> f64 {
        let v = self.vertices;
        // Constant traces reproduce their exact jump, even when barycentric
        // coefficient summation would lose low bits of the absolute offset.
        (values[v[0]] - values[v[3]])
            + q[1]*(values[v[1]]-values[v[0]]) + q[2]*(values[v[2]]-values[v[0]])
            + q[4]*(values[v[4]]-values[v[3]]) + q[5]*(values[v[5]]-values[v[3]])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Bound {
    pub(super) name: String,
    // Exact paired triangles can use the same pointwise constitutive rule
    // without claiming nonmatching geometry or repeating planar clipping.
    matching_only: bool,
    resistances: ResistanceField,
    faces: Arc<[Face]>,
    stencils: Arc<[Stencil]>,
    // Pointwise source answers use these same immutable geometric stencils.
    quadrature_resistances: Option<Vec<[InterfaceResistance; 3]>>,
}

impl Bound {
    pub(super) fn build(cx: &Cx<'_>, mesh: &ConductionMesh, boundary: &ThermalBoundary,
        surface: &NonmatchingSurface, exact: &BTreeSet<(usize,usize)>) -> Result<Self, ConductionError> {
        let name = &surface.name;
        poll(cx,0)?;
        Self::admit_pair_budget(
            name,
            surface.side_a.len(),
            surface.side_b.len(),
            &surface.options,
        )?;
        let a = surface.side_a.iter().map(|&s| Face::read(mesh,boundary,s,name)).collect::<Result<Vec<_>,_>>()?;
        let b = surface.side_b.iter().map(|&s| Face::read(mesh,boundary,s,name)).collect::<Result<Vec<_>,_>>()?;
        let av: BTreeSet<_> = a.iter().flat_map(|f| f.vertices).collect();
        if b.iter().flat_map(|f| f.vertices).any(|v| av.contains(&v)) {
            return Err(error(name,"contact sides must own distinct temperature nodes"));
        }
        let stencils = Self::refine(
            cx,
            name,
            &a,
            &b,
            &surface.options,
            surface.allow_partial_overlap,
            &|index| surface.resistances.at(index).value_m2_k_per_w(),
            &|key| exact.contains(&key),
        )?;
        Ok(Self {
            name: name.clone(),
            matching_only: false,
            resistances: surface.resistances.clone(),
            faces: a.into_iter().chain(b).collect::<Vec<_>>().into(),
            stencils: stencils.into(),
            quadrature_resistances: None,
        })
    }

    /// The pair tests two sides of `a` and `b` faces need, refused before any geometry work
    /// when they exceed the budget.
    fn admit_pair_budget(
        name: &str,
        a: usize,
        b: usize,
        options: &NonmatchingOptions,
    ) -> Result<(), ConductionError> {
        let count = a
            .checked_add(b)
            .ok_or_else(|| error(name, "contact face count overflow"))?;
        let tests = count
            .checked_mul(count.saturating_sub(1))
            .map(|n| n / 2)
            .ok_or_else(|| error(name, "contact pair budget overflow"))?;
        if tests > options.max_pair_tests {
            return Err(error(
                name,
                "nonmatching pair-test budget exhausted before geometry work",
            ));
        }
        Ok(())
    }

    /// The common refinement of two coplanar lists of faces: one stencil per overlap triangle,
    /// after the plane, orientation, same-side overlap and coverage checks. The faces need not
    /// share a mesh: a slot only names a face, and a vertex only an entry of its side's trace.
    /// `resistance_at` gives the resistance of an A face by its index, `delegated` says whether
    /// a pair of slots is an exact matching pair.
    fn refine(
        cx: &Cx<'_>,
        name: &str,
        a: &[Face],
        b: &[Face],
        options: &NonmatchingOptions,
        allow_partial_overlap: bool,
        resistance_at: &dyn Fn(usize) -> f64,
        delegated: &dyn Fn((usize, usize)) -> bool,
    ) -> Result<Vec<Stencil>, ConductionError> {
        // Keep the projection and clipping arithmetic independent of which
        // physical trace is called A. Nonlinear laws must sample the same
        // quadrature points when their ordered source coordinates are reversed.
        let reference = a.iter().chain(b).min_by_key(|face| face.slot)
            .expect("nonempty admitted contact sides");
        let origin = reference.points[0];
        let normal = reference.normal;
        let side_a_sign = if a.iter().any(|face| face.slot == reference.slot) { 1.0 } else { -1.0 };
        let axis = (0..3).max_by(|&i,&j| normal[i].abs().total_cmp(&normal[j].abs())).unwrap_or(0);
        let u = (axis+1)%3; let v = (axis+2)%3;
        let mut scale = 0.0_f64;
        for face in a.iter().chain(b) { for point in face.points { for d in 0..3 {
            scale = scale.max(finite(point[d]-origin[d],name)?.abs());
        } } }
        if !scale.is_finite() || scale <= 0.0 || options.plane_tolerance_m/scale > 1e-6 {
            return Err(error(name,"invalid planar span or plane tolerance larger than 1e-6 of the span"));
        }
        let area_scale = finite(scale*scale/normal[axis].abs(),name)?;
        if area_scale <= 0.0 { return Err(error(name,"projected contact area underflow")); }
        let project = |face: &Face, sign: f64| -> Result<Triangle,ConductionError> {
            let dot = face.normal.iter().zip(normal).map(|(x,y)| x*y).sum::<f64>();
            if !dot.is_finite() || sign*dot < 1.0-256.0*f64::EPSILON {
                return Err(error(name,"contact facets are not coplanar with consistent opposing normals"));
            }
            let mut points = [[0.0;2];3];
            let mut ids = face.vertices;
            for (i,p) in face.points.iter().enumerate() {
                let delta = [p[0]-origin[0],p[1]-origin[1],p[2]-origin[2]];
                let distance = finite(delta.iter().zip(normal).map(|(x,y)|x*y).sum(),name)?;
                if distance.abs() > options.plane_tolerance_m {
                    return Err(error(name,"contact vertices leave the declared plane tolerance"));
                }
                points[i] = [delta[u]/scale,delta[v]/scale];
            }
            let det = cross(points[0],points[1],points[2]);
            if !det.is_finite() || det == 0.0 { return Err(error(name,"degenerate projected contact triangle")); }
            if det < 0.0 { points.swap(1,2); ids.swap(1,2); }
            Ok(Triangle { points, ids, slot:face.slot, area:face.area })
        };
        let ta = a.iter().map(|f|project(f,side_a_sign)).collect::<Result<Vec<_>,_>>()?;
        let tb = b.iter().map(|f|project(f,-side_a_sign)).collect::<Result<Vec<_>,_>>()?;
        let tolerance = options.coverage_relative_tolerance;
        let mut at = 0;
        for side in [&ta,&tb] { for i in 0..side.len() { for j in i+1..side.len() {
            poll(cx,at)?; at+=1;
            let polygon = intersection(&side[i],&side[j]);
            let area = polygon_area(&polygon)*area_scale;
            if !area.is_finite() || area > tolerance*side[i].area.min(side[j].area) {
                return Err(error(name,"overlapping facets within one contact side"));
            }
        } } }
        let mut coverage = BTreeMap::<usize,f64>::new();
        let mut stencils = Vec::new();
        for (resistance_index,left) in ta.iter().enumerate() { for right in &tb {
            poll(cx,at)?; at+=1;
            let polygon = intersection(left,right);
            for i in 1..polygon.len().saturating_sub(1) {
                let points = [polygon[0],polygon[i],polygon[i+1]];
                let area = finite(0.5*cross(points[0],points[1],points[2])*area_scale,name)?;
                if area <= 0.0 { continue; }
                if stencils.len() >= options.max_overlap_triangles {
                    return Err(error(name,"nonmatching overlap-triangle budget exhausted"));
                }
                for slot in [left.slot,right.slot] {
                    let sum = coverage.entry(slot).or_insert(0.0);
                    *sum = finite(*sum+area,name)?;
                }
                let mut basis = [[0.0;6];3];
                for (q,row) in basis.iter_mut().enumerate() {
                    let p = [0,1].map(|d| (2.0/3.0)*points[q][d]
                        +(1.0/6.0)*points[(q+1)%3][d]+(1.0/6.0)*points[(q+2)%3][d]);
                    let l = barycentric(left,p,name)?; let r = barycentric(right,p,name)?;
                    if l.iter().chain(&r).any(|x| *x < -32.0*tolerance || *x > 1.0+32.0*tolerance) {
                        return Err(error(name,"unstable or extrapolated basis evaluation on a contact overlap"));
                    }
                    for k in 0..3 { row[k]=l[k]; row[k+3]=-r[k]; }
                }
                let weight_m2 = finite(area/3.0,name)?;
                let weighted_conductance = finite(weight_m2/resistance_at(resistance_index),name)?;
                if weight_m2 <= 0.0 || weighted_conductance <= 0.0 {
                    return Err(error(name,"contact quadrature weight or conductance underflow"));
                }
                let key = (left.slot.min(right.slot),left.slot.max(right.slot));
                stencils.push(Stencil { pair:super::InterfaceFacePair { side_a:left.slot, side_b:right.slot },
                    vertices:[left.ids[0],left.ids[1],left.ids[2],right.ids[0],right.ids[1],right.ids[2]],
                    resistance_index, basis, weight_m2, delegated:delegated(key) });
            }
        } }
        if allow_partial_overlap {
            if stencils.is_empty() {
                return Err(error(
                    name,
                    "partial-overlap contact sides have zero positive overlap area",
                ));
            }
            for face in a.iter().chain(b) {
                let area = coverage.get(&face.slot).copied().unwrap_or(0.0);
                if area > face.area * (1.0 + tolerance) {
                    return Err(error(
                        name,
                        format!(
                            "contact face {} is multiply covered: overlap {area}, face {} m2",
                            face.slot, face.area
                        ),
                    ));
                }
            }
        } else {
            for face in a.iter().chain(b) {
                let area = coverage.get(&face.slot).copied().unwrap_or(0.0);
                if (area-face.area).abs() > tolerance*face.area {
                    return Err(error(name,format!("contact face {} is not completely and singly covered: overlap {area}, face {} m2",face.slot,face.area)));
                }
            }
        }
        poll(cx,at)?;
        Ok(stencils)
    }

    pub(super) fn validate_for(&self, mesh: &ConductionMesh, boundary: &ThermalBoundary) -> Result<(),ConductionError> {
        for face in self.faces.iter() {
            if !face.same_bits(&Face::read(mesh,boundary,face.slot,&self.name)?) {
                return Err(error(&self.name,"nonmatching contact mesh changed after binding"));
            }
        }
        Ok(())
    }
    pub(super) fn assemble_into(&self,cx:&Cx<'_>,coo:&mut Coo)->Result<(),ConductionError> {
        for (index,stencil) in self.stencils.iter().enumerate() {
            poll(cx,index)?;
            if stencil.delegated && self.quadrature_resistances.is_none() {continue;}
            for (point,q) in stencil.basis.iter().enumerate() {
                let g=1.0/self.resistance_at(index,point).value_m2_k_per_w();
                for i in 0..6 { for j in i..6 {
                let value=finite((g*stencil.weight_m2)*(q[i]*q[j]),&self.name)?;
                coo.push(stencil.vertices[i],stencil.vertices[j],value);
                if i!=j {coo.push(stencil.vertices[j],stencil.vertices[i],value);}
            } } }
        }
        Ok(())
    }
    fn check_field(&self,values:&[f64])->Result<(),ConductionError> {
        for face in self.faces.iter() { for vertex in face.vertices {
            if vertex>=values.len() || !values[vertex].is_finite() {
                return Err(error(&self.name,"contact field has missing or nonfinite trace entries"));
            }
        } }
        Ok(())
    }
    /// Only the non-delegated portion; matching flux is merged by the owner.
    pub(super) fn flux(&self,values:&[f64])->Result<Option<InterfaceFlux>,ConductionError> {
        self.check_field(values)?;
        let mut area=0.0; let mut heat=0.0; let mut conductance=0.0;
        let uniform=if self.quadrature_resistances.is_some() {None} else {self.resistances.uniform_conductance()};
        for (index,stencil) in self.stencils.iter().enumerate() {
            if stencil.delegated && self.quadrature_resistances.is_none() {continue;}
            for (point,q) in stencil.basis.iter().enumerate() {
                let g=1.0/self.resistance_at(index,point).value_m2_k_per_w();
                area=finite(area+stencil.weight_m2,&self.name)?;
                heat=finite(heat+g*stencil.weight_m2*stencil.jump(values,q),&self.name)?;
                if uniform.is_none() {conductance=finite(conductance+g*stencil.weight_m2,&self.name)?;}
            }
        }
        if area==0.0 {return Ok(None);}
        // Preserve the original uniform arithmetic, including constant maps.
        let conductance=finite(uniform.map_or(conductance,|g|area*g),&self.name)?;
        if conductance<=0.0 {return Err(error(&self.name,"contact conductance underflow"));}
        let representative=self.representative_resistance();
        Ok(Some(InterfaceFlux {interface:self.name.clone(),area_m2:area,
            conductance_w_per_k:conductance,mean_jump_k:finite(heat/conductance,&self.name)?,
            heat_rate_a_to_b_w:heat,card_identity:representative.card_identity(),receipt:representative.receipt().clone()}))
    }
    /// Total `lambda^T K_contact T`, including any exactly matched subpatch.
    pub(super) fn log_resistance_pullback(&self,cx:&Cx<'_>,temperature:&[f64],lambda:&[f64])->Result<f64,ConductionError> {
        self.check_field(temperature)?;self.check_field(lambda)?;
        let mut result=0.0;
        for (index,stencil) in self.stencils.iter().enumerate() {
            poll(cx,index)?;
            for (point,q) in stencil.basis.iter().enumerate() {
                let g=1.0/self.resistance_at(index,point).value_m2_k_per_w();
                result=finite(result+g*stencil.weight_m2*stencil.jump(temperature,q)*stencil.jump(lambda,q),&self.name)?;
            }
        }
        Ok(result)
    }
    pub(super) fn resistances(&self)->Vec<f64> {
        if let Some(values)=&self.quadrature_resistances {
            return values.iter().flatten().map(InterfaceResistance::value_m2_k_per_w).collect();
        }
        self.stencils.iter().map(|stencil|self.resistances.at(stencil.resistance_index).value_m2_k_per_w()).collect()
    }
    pub(super) fn is_mapped(&self)->bool { self.quadrature_resistances.is_some() || self.resistances.mapped() }
    pub(super) fn resistance_sources(&self)->Option<&[(usize,InterfaceResistance)]> { self.resistances.sources() }
    pub(super) fn representative_resistance(&self)->&InterfaceResistance {
        self.quadrature_resistances.as_ref().and_then(|values|values.first())
            .map_or_else(||self.resistances.representative(),|values|&values[0])
    }

    fn resistance_at(&self, triangle:usize, point:usize)->&InterfaceResistance {
        self.quadrature_resistances.as_ref().map_or_else(
            ||self.resistances.at(self.stencils[triangle].resistance_index), |values|&values[triangle][point])
    }

    pub(super) fn triangle_count(&self)->usize {self.stencils.len()}

    pub(super) fn is_nonmatching(&self)->bool {!self.matching_only}

    pub(super) fn at_quadrature(&self,cx:&Cx<'_>,temperature:&[f64],
        mut query:impl FnMut(super::InterfaceFacePair,usize,f64,[f64;2])->Result<InterfaceResistance,ConductionError>)
        ->Result<Self,ConductionError> {
        self.at_state_quadrature(cx,temperature,None,|pair,index,weight,traces,_|
            query(pair,index,weight,traces))
    }

    /// The same retained geometry with one companion P1 source coordinate.
    pub(super) fn at_state_quadrature(&self,cx:&Cx<'_>,temperature:&[f64],companion:Option<&[f64]>,
        mut query:impl FnMut(super::InterfaceFacePair,usize,f64,[f64;2],Option<[f64;2]>)
            ->Result<InterfaceResistance,ConductionError>)->Result<Self,ConductionError> {
        self.check_field(temperature)?;
        if let Some(field)=companion {self.check_field(field)?;}
        let mut values=Vec::new();
        values.try_reserve_exact(self.stencils.len()).map_err(|_|error(&self.name,"quadrature source allocation refused"))?;
        for (index,stencil) in self.stencils.iter().enumerate() {
            poll(cx,index)?;
            let v=stencil.vertices;
            let mut sample=|point:usize|->Result<InterfaceResistance,ConductionError> {
                let q=stencil.basis[point];
                let traces=|field:&[f64]|->Result<[f64;2],ConductionError> {
                    Ok([finite(field[v[0]]+q[1]*(field[v[1]]-field[v[0]])
                        +q[2]*(field[v[2]]-field[v[0]]),&self.name)?,
                        finite(field[v[3]]-q[4]*(field[v[4]]-field[v[3]])
                        -q[5]*(field[v[5]]-field[v[3]]),&self.name)?])
                };
                let resistance=query(stencil.pair,index*3+point,stencil.weight_m2,traces(temperature)?,
                    companion.map(traces).transpose()?)?;
                let g=1.0/resistance.value_m2_k_per_w();
                if !g.is_finite() || g<=0.0 || !(g*stencil.weight_m2).is_finite()
                    || g*stencil.weight_m2<=0.0 {
                    return Err(error(&self.name,"quadrature contact conductance is unrepresentable"));
                }
                Ok(resistance)
            };
            values.push([sample(0)?,sample(1)?,sample(2)?]);
        }
        let mut result=self.clone();
        result.quadrature_resistances=Some(values);
        Ok(result)
    }

    /// dK(T)/dT * T at the SAME point samples as the frozen weak form.
    /// The signed test trace shares a common scalar heat, so its columns sum
    /// to zero. This is generally nonsymmetric; the caller retains its transpose.
    pub(super) fn temperature_feedback(&self,cx:&Cx<'_>,temperature:&[f64],
        partials:&[[f64;2]],coo:&mut Coo)->Result<(),ConductionError> {
        self.check_field(temperature)?;
        if self.quadrature_resistances.is_none() || self.stencils.len().checked_mul(3)!=Some(partials.len()) {
            return Err(error(&self.name,"quadrature contact partials do not match the retained physical samples"));
        }
        for (index,stencil) in self.stencils.iter().enumerate() {
            poll(cx,index)?;
            for (point,q) in stencil.basis.iter().enumerate() {
                let g=1.0/self.resistance_at(index,point).value_m2_k_per_w();
                let load=finite(finite(g*stencil.weight_m2,&self.name)?*stencil.jump(temperature,q),&self.name)?;
                let derivatives=partials[index*3+point];
                for j in 0..6 {
                    let source_weight=if j<3 {derivatives[0]*q[j]} else {-derivatives[1]*q[j]};
                    let factor=finite(finite(-g*source_weight,&self.name)?*load,&self.name)?;
                    for i in 0..6 {
                        coo.push(stencil.vertices[i],stencil.vertices[j],finite(q[i]*factor,&self.name)?);
                    }
                }
            }
        }
        Ok(())
    }
}

/// The barycentric weights of a triangle's three degree-two quadrature points: point `q` has
/// 2/3 at vertex `q` and 1/6 at the other two. Each point carries a third of the area.
pub(crate) fn degree_two_weights(q: usize) -> [f64; 3] {
    [0, 1, 2].map(|i| if i == q { 2.0 / 3.0 } else { 1.0 / 6.0 })
}

/// One face of a trace handed to [`trace_overlaps`]: its three vertices as its side numbers
/// them, their positions, its unit normal out of its body and its area.
#[cfg(feature = "component")]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TraceFace {
    pub(crate) vertices: [usize; 3],
    pub(crate) points: [[f64; 3]; 3],
    pub(crate) normal: [f64; 3],
    pub(crate) area: f64,
}

/// A degree-two quadrature point of the common refinement of two traces: side A's three
/// vertices with their P1 weights there, side B's, and the point's weight [m²].
#[cfg(feature = "component")]
pub(crate) type OverlapPoint = ([(usize, f64); 3], [(usize, f64); 3], f64);

/// The quadrature points of the common refinement of two traces that need not share a mesh,
/// by the routine that binds a [`NonmatchingSurface`] on one mesh and under the same checks
/// and budgets.
#[cfg(feature = "component")]
pub(crate) fn trace_overlaps(
    cx: &Cx<'_>,
    name: &str,
    a: &[TraceFace],
    b: &[TraceFace],
    options: &NonmatchingOptions,
) -> Result<Vec<OverlapPoint>, ConductionError> {
    if a.is_empty() || b.is_empty() || !options.admitted() {
        return Err(error(
            name,
            "both traces must have faces under a valid explicit geometry and work policy",
        ));
    }
    poll(cx, 0)?;
    Bound::admit_pair_budget(name, a.len(), b.len(), options)?;
    // A slot only names a face: side A's come first, side B's after them.
    let faces = |side: &[TraceFace], first: usize| -> Vec<Face> {
        side.iter()
            .enumerate()
            .map(|(index, face)| Face {
                slot: first + index,
                vertices: face.vertices,
                points: face.points,
                normal: face.normal,
                area: face.area,
            })
            .collect()
    };
    let (faces_a, faces_b) = (faces(a, 0), faces(b, a.len()));
    let stencils = Bound::refine(cx, name, &faces_a, &faces_b, options, false, &|_| 1.0, &|_| false)?;
    let mut points = Vec::with_capacity(3 * stencils.len());
    for stencil in &stencils {
        for row in &stencil.basis {
            points.push((
                [0, 1, 2].map(|k| (stencil.vertices[k], row[k])),
                [0, 1, 2].map(|k| (stencil.vertices[k + 3], -row[k + 3])),
                stencil.weight_m2,
            ));
        }
    }
    Ok(points)
}

struct Triangle {points:[[f64;2];3],ids:[usize;3],slot:usize,area:f64}
fn cross(a:[f64;2],b:[f64;2],c:[f64;2])->f64 {
    (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
}
fn intersection(a:&Triangle,b:&Triangle)->Vec<[f64;2]> {
    // Fixed operand order also fixes the polygon's fan anchor. A different
    // fan is equivalent for constant resistance but changes nonlinear
    // quadrature and its tangent, despite representing the same contact.
    let (a,b)=if a.slot<=b.slot {(a,b)} else {(b,a)};
    let mut polygon=a.points.to_vec();
    for edge in 0..3 {
        if polygon.is_empty(){break;}
        let u=b.points[edge];let v=b.points[(edge+1)%3];
        let mut next=Vec::with_capacity(6);
        let mut old=*polygon.last().expect("nonempty polygon");
        let mut d_old=cross(u,v,old);
        for &point in &polygon {
            let d=cross(u,v,point);
            if (d>=0.0)!=(d_old>=0.0) {
                let t=d_old/(d_old-d);
                next.push([old[0]+t*(point[0]-old[0]),old[1]+t*(point[1]-old[1])]);
            }
            if d>=0.0 {next.push(point);}
            old=point;d_old=d;
        }
        polygon=next;
    }
    polygon
}
fn polygon_area(points:&[[f64;2]])->f64 {
    (1..points.len().saturating_sub(1)).map(|i|0.5*cross(points[0],points[i],points[i+1])).sum()
}
fn barycentric(triangle:&Triangle,p:[f64;2],name:&str)->Result<[f64;3],ConductionError> {
    let [a,b,c]=triangle.points;let d=cross(a,b,c);
    let l1=finite(cross(a,p,c)/d,name)?;let l2=finite(cross(a,b,p)/d,name)?;
    Ok([finite(1.0-l1-l2,name)?,l1,l2])
}
fn finite(value:f64,name:&str)->Result<f64,ConductionError> {
    if value.is_finite(){Ok(value)}else{Err(error(name,"nonfinite contact integration arithmetic"))}
}
fn poll(cx:&Cx<'_>,at:usize)->Result<(),ConductionError> {
    cx.checkpoint().map_err(|_|ConductionError::Cancelled{stage:"nonmatching-contact",at})
}
fn error(name:&str,what:impl Into<String>)->ConductionError {
    ConductionError::Interface{interface:name.into(),what:what.into(),
        fix:"supply two complete, disjoint, oppositely oriented planar tessellations with independent nodes and adequate explicit geometry budgets".into()}
}
