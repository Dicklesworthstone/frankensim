//! Lower a surface-water scene element onto the normal stream and heat wires.

use fs_lbm::film::runoff::{Cell, Edge, Friction, Outlet, Readings, Runoff, State, Surface};
use fs_ports::component::{Component, PortSpec};
use fs_system::{NodeId, System, SystemBuilder};

use super::{J, Refusal, fields, number, positive, with_cx};

pub(super) struct Declared {
    probes: Vec<(String, usize)>,
    initial: Readings,
    density: f64,
}

fn integer(x: &J, what: &str) -> Result<usize, String> {
    x.number_raw()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("{what}: expected a nonnegative integer"))
}

fn vector<const N: usize>(x: &J, what: &str) -> Result<[f64; N], String> {
    let a = x
        .as_array()
        .filter(|v| v.len() == N)
        .ok_or_else(|| format!("{what}: expected {N} numbers"))?;
    let mut values = [0.0; N];
    for (i, slot) in values.iter_mut().enumerate() {
        *slot = a[i]
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("{what}[{i}]: expected a finite number"))?;
    }
    Ok(values)
}

pub(super) fn add(
    builder: &mut SystemBuilder,
    name: &str,
    d: &J,
    what: &str,
) -> Result<(NodeId, Vec<PortSpec>, Declared), Refusal> {
    fs_system::ComponentOracleTable::tracked_defaults()
        .require_validated_type::<Runoff>()
        .map_err(|e| Refusal::Admission(format!("{what}: {e:?}")))?;
    fields(
        d,
        &[
            "kind",
            "shape",
            "spacing_m",
            "cells",
            "gravity_m_s2",
            "density_kg_m3",
            "friction",
            "inlet",
            "outfall",
            "outlet",
            "probes",
        ],
        what,
    )?;
    let req = |key| d.get(key).ok_or_else(|| format!("{what}: missing {key}"));
    let Some([nx, ny]) = req("shape")?.as_array() else {
        return Err(format!("{what}.shape: expected [nx,ny]").into());
    };
    let shape = [integer(nx, what)?, integer(ny, what)?];
    let rows = req("cells")?
        .as_array()
        .filter(|v| {
            (1..=65536).contains(&v.len()) && shape[0].checked_mul(shape[1]) == Some(v.len())
        })
        .ok_or_else(|| format!("{what}: expected nx*ny cells (1 to 65536)"))?;
    let mut cells = Vec::with_capacity(rows.len());
    let mut bed_m = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let [z, depth_m, x, y] = vector(row, &format!("{what}.cells[{i}]"))?;
        bed_m.push(z);
        cells.push(Cell {
            depth_m,
            discharge_m2_s: [x, y],
        });
    }
    let friction = req("friction")?;
    let friction = if friction.as_str() == Some("inviscid") {
        Friction::Inviscid
    } else {
        fields(friction, &["manning_n", "source"], what)?;
        Friction::Manning {
            n: positive(friction, "manning_n", what)?,
            source: friction
                .str_field("source")
                .ok_or_else(|| format!("{what}: name the source of manning_n"))?
                .to_owned(),
        }
    };
    let outfall = match d.get("outfall").map(J::as_str) {
        None => None,
        Some(Some("west")) => Some(Edge::West),
        Some(Some("east")) => Some(Edge::East),
        Some(Some("south")) => Some(Edge::South),
        Some(Some("north")) => Some(Edge::North),
        _ => return Err(format!("{what}: outfall must be west, east, south or north").into()),
    };
    let outlet = if let Some(o) = d.get("outlet") {
        fields(o, &["cell", "sill_m", "rating"], what)?;
        let knots = o
            .get("rating")
            .and_then(J::as_array)
            .ok_or_else(|| format!("{what}: outlet requires [depth_m,flow_m3_s] pairs"))?;
        Some(Outlet {
            cell: integer(
                o.get("cell")
                    .ok_or_else(|| format!("{what}: missing outlet cell"))?,
                what,
            )?,
            sill_m: number(o, "sill_m", what)?,
            rating: knots
                .iter()
                .map(|k| vector(k, what))
                .collect::<Result<_, _>>()?,
        })
    } else {
        None
    };
    let mut probes = Vec::new();
    if let Some(p) = d.get("probes") {
        for (id, index) in p
            .as_object()
            .filter(|a| a.len() <= 16)
            .ok_or_else(|| format!("{what}: probes must name up to 16 cells"))?
        {
            let i = integer(index, what)?;
            if i >= cells.len()
                || id.is_empty()
                || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return Err(format!("{what}: invalid probe name or cell {id:?}={i}").into());
            }
            probes.push((id.clone(), i));
        }
    }
    let density = positive(d, "density_kg_m3", what)?;
    let s = Surface {
        shape,
        spacing_m: vector(req("spacing_m")?, what)?,
        bed_m,
        gravity_m_s2: positive(d, "gravity_m_s2", what)?,
        density_kg_m3: density,
        friction: Some(friction),
        inlet: d.get("inlet").map(|i| integer(i, what)).transpose()?,
        outfall,
        outlet,
    };
    let (owner, state, initial) = with_cx(|cx| {
        let owner = Runoff::new(s, rows.len(), cx)?;
        let state = owner.state(cells)?;
        let initial = owner.readings(&state, cx)?;
        Ok::<_, fs_lbm::film::runoff::Refusal>((owner, state, initial))
    })
    .map_err(|e| format!("{what}: surface water refused: {e:?}"))?;
    let ports = owner.ports().to_vec();
    let node = builder
        .add(name, owner, state)
        .map_err(|e| Refusal::Admission(e.to_string()))?;
    Ok((
        node,
        ports,
        Declared {
            probes,
            initial,
            density,
        },
    ))
}

impl Declared {
    pub(super) fn values(&self, system: &System, node: NodeId) -> Vec<(String, f64)> {
        let output = |port: &str, initial| {
            if system.steps() == 0 {
                return initial;
            }
            let p = system.port(node, port).expect("runoff output");
            system.last_output(p)[0]
        };
        let mut v = vec![
            ("volume_m3".into(), output("volume", self.initial.volume_m3)),
            (
                "below_spill_m3".into(),
                output("below_spill", self.initial.below_spill_m3),
            ),
            ("volume_defect_m3".into(), output("volume_defect", 0.0)),
            (
                "max_depth_m".into(),
                output("max_depth", self.initial.max_depth_m),
            ),
            (
                "max_speed_m_s".into(),
                output("max_speed", self.initial.max_speed_m_s),
            ),
            (
                "outfall_m3_s".into(),
                -output("outfall", 0.0) / self.density,
            ),
            ("outlet_m3_s".into(), -output("outlet", 0.0) / self.density),
        ];
        let cells = system.state::<State>(node).expect("runoff state").cells();
        for (id, i) in &self.probes {
            v.push((format!("{id}.depth_m"), cells[*i].depth_m));
            v.push((format!("{id}.speed_m_s"), cells[*i].speed_m_s()));
        }
        v
    }
}
