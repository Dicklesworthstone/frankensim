//! Members that run unbroken through nodes between their ends.
//!
//! A joist that frames into the middle of a beam meets the beam at a node, and
//! the beam does not end there. [`ThroughMembers`] cuts such a member into the
//! pieces the solver needs, moves its loads onto them, and joins the solved
//! pieces into one response over the whole member. Loads and results stay in
//! whole-member positions throughout.

use super::element::{Element, POSITION_ROUNDING, dot, located};
use super::{
    Frame3dModel, FrameSolution, LoadCase, Member, MemberEigenstrain, MemberLoad, MemberResponse,
    RIGID_END, invalid,
};
use crate::SolidError;

/// Shortest piece, as a fraction of its member.
const SHORTEST_PIECE: f64 = 1e-9;

/// The pieces of one member.
#[derive(Debug, Clone, PartialEq)]
struct Pieces {
    /// Index of the first piece; the others follow it.
    first: usize,
    /// Where each piece begins on the whole member [m].
    starts: Vec<f64>,
    /// Length of each piece as the solver computes it [m].
    lengths: Vec<f64>,
    /// Length of the whole member [m].
    length: f64,
}

/// How the members of a frame were cut at the nodes they run through.
#[derive(Debug, Clone, PartialEq)]
pub struct ThroughMembers {
    members: Vec<Pieces>,
    whole: Vec<usize>,
}

impl ThroughMembers {
    /// Cut each member of `model` at the nodes listed for it in `through`, in
    /// any order. The member meets such a node at the foot of the perpendicular
    /// from the node to its axis, and a rigid arm joins the two. End releases
    /// stay at the ends of the whole member.
    ///
    /// # Errors
    /// A list of the wrong length, a missing node, an end node, or a node whose
    /// foot is not inside the member and apart from the others.
    pub fn split(
        model: &Frame3dModel,
        through: &[Vec<usize>],
    ) -> Result<(Frame3dModel, Self), SolidError> {
        if through.len() != model.members.len() {
            return Err(invalid("every member needs its own list of through nodes"));
        }
        let mut out = Frame3dModel {
            members: Vec::with_capacity(model.members.len()),
            ..model.clone()
        };
        let mut names = Self {
            members: Vec::with_capacity(model.members.len()),
            whole: Vec::with_capacity(model.members.len()),
        };
        for (index, (member, nodes)) in model.members.iter().zip(through).enumerate() {
            let named = |what: &str| invalid(&format!("member {index}: {what}"));
            let known = |&node: &usize| {
                model
                    .nodes_m
                    .get(node)
                    .is_some_and(|x| x.iter().all(|c| c.is_finite()))
            };
            if !member.nodes.iter().chain(nodes).all(known) {
                return Err(named("a node is missing or not finite"));
            }
            if member.nodes[0] == member.nodes[1]
                || nodes.iter().any(|node| member.nodes.contains(node))
            {
                return Err(named(
                    "a member needs two different end nodes, and does not run through either",
                ));
            }
            let element = |member: &Member| {
                Element::new(member, &model.nodes_m).map_err(|error| match error {
                    SolidError::InvalidInput { what } => named(&what),
                    other => other,
                })
            };
            let whole = element(member)?;
            let axis = whole.axes[0];
            let mut stops: Vec<(f64, usize, [f64; 3])> = nodes
                .iter()
                .map(|&node| {
                    let from: [f64; 3] =
                        core::array::from_fn(|a| model.nodes_m[node][a] - whole.start[a]);
                    let station = dot(from, axis);
                    let arm = core::array::from_fn(|a| station * axis[a] - from[a]);
                    (station, node, arm)
                })
                .collect();
            stops.sort_by(|a, b| a.0.total_cmp(&b.0));
            stops.insert(0, (0.0, member.nodes[0], member.offsets_m[0]));
            stops.push((whole.length, member.nodes[1], member.offsets_m[1]));

            let mut pieces = Pieces {
                first: out.members.len(),
                starts: Vec::with_capacity(stops.len() - 1),
                lengths: Vec::with_capacity(stops.len() - 1),
                length: whole.length,
            };
            for (at, pair) in stops.windows(2).enumerate() {
                let [(start, i, arm_i), (end, j, arm_j)] = [pair[0], pair[1]];
                if !(end - start > SHORTEST_PIECE * whole.length) {
                    return Err(named(
                        "through nodes must lie inside the member and apart from each other",
                    ));
                }
                let piece = Member {
                    nodes: [i, j],
                    offsets_m: [arm_i, arm_j],
                    ends: [
                        if at == 0 { member.ends[0] } else { RIGID_END },
                        if at + 2 == stops.len() {
                            member.ends[1]
                        } else {
                            RIGID_END
                        },
                    ],
                    ..*member
                };
                pieces.starts.push(start);
                pieces.lengths.push(element(&piece)?.length);
                out.members.push(piece);
                names.whole.push(index);
            }
            names.members.push(pieces);
        }
        Ok((out, names))
    }

    /// The whole member that a solver member index belongs to.
    #[must_use]
    pub fn whole(&self, piece: usize) -> usize {
        self.whole[piece]
    }

    /// Move the loads of a case from whole members to their pieces.
    ///
    /// # Errors
    /// A load on a missing member, off its member, or not finite.
    pub fn case(&self, case: &LoadCase) -> Result<LoadCase, SolidError> {
        let mut out = LoadCase {
            nodal: case.nodal.clone(),
            prescribed: case.prescribed.clone(),
            ..LoadCase::default()
        };
        let find = |member: usize| {
            self.members
                .get(member)
                .ok_or_else(|| invalid("a load names a missing member"))
        };
        for load in &case.member {
            find(load.member())?.place(load, &mut out.member)?;
        }
        for strain in &case.eigenstrain {
            let pieces = find(strain.member)?;
            out.eigenstrain
                .extend((0..pieces.starts.len()).map(|at| MemberEigenstrain {
                    member: pieces.first + at,
                    ..*strain
                }));
        }
        Ok(out)
    }

    /// Section response of every whole member, in the order of the model.
    #[must_use]
    pub fn responses(&self, solution: &FrameSolution) -> Vec<MemberResponse> {
        self.members
            .iter()
            .enumerate()
            .map(|(index, pieces)| {
                let solved = &solution.members[pieces.first..pieces.first + pieces.starts.len()];
                let mut joined = MemberResponse::joined(solved, &pieces.starts, pieces.length);
                joined.member = index;
                joined
            })
            .collect()
    }
}

impl Pieces {
    /// Put the parts of one load on the pieces it touches.
    fn place(&self, load: &MemberLoad, out: &mut Vec<MemberLoad>) -> Result<(), SolidError> {
        let [from, to] = located(self.length, load)?.map(|x| {
            // A load placed at a through node lies exactly there.
            self.starts
                .iter()
                .copied()
                .find(|start| (x - start).abs() <= POSITION_ROUNDING * self.length)
                .unwrap_or(x)
        });
        match *load {
            MemberLoad::Point {
                axes,
                force_n,
                moment_nm,
                ..
            } => {
                let at = self.starts.iter().rposition(|start| *start <= from);
                let at = at.unwrap_or(0);
                out.push(MemberLoad::Point {
                    member: self.first + at,
                    axes,
                    at_m: (from - self.starts[at]).min(self.lengths[at]),
                    force_n,
                    moment_nm,
                });
            }
            MemberLoad::Uniform {
                axes,
                force_n_per_m,
                ..
            } => {
                for (at, &start) in self.starts.iter().enumerate() {
                    let end = self.starts.get(at + 1).copied().unwrap_or(self.length);
                    let (a, b) = (from.max(start), to.min(end));
                    if a < b {
                        out.push(MemberLoad::Uniform {
                            member: self.first + at,
                            axes,
                            from_m: a - start,
                            to_m: (b < end).then(|| (b - start).min(self.lengths[at])),
                            force_n_per_m,
                        });
                    }
                }
            }
        }
        Ok(())
    }
}
