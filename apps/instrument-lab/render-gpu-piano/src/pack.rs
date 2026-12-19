//! The program as flat device buffers for the GPU kernel (`kernel.h`): real constants, damper reals,
//! integer maps, damper flags and the state, with the offsets the kernel reads from its parameter block.
use crate::plan::{Mat, Program};

/// Parameter-block slots, in order; `kernel.h` sees them as `#define P_<NAME> <index>`.
pub const PARAMS: &[&str] = &[
    "N",
    "R",
    "NG",
    "NP",
    "NC",
    "STEPS",
    "DAMP",
    "MAXG",
    "MAXS",
    "GROUP_BLOCKS",
    "BOARD_BLOCKS",
    "RPW",
    "SKIP",
    // constants
    "QQ",
    "QV",
    "VQ",
    "VV",
    "BQ",
    "BV",
    "OM2",
    "A",
    "HAM",
    "CROSS",
    "SLD",
    "SLB",
    "SBINV",
    "GM",
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "K1",
    "K2",
    "K3",
    "K4",
    "K5",
    "K6",
    "K7",
    "E2",
    "E3",
    "GT",
    "CLIFT",
    // damper reals (single-barrier composed half-step)
    "C00",
    "C01",
    "C11",
    "SHAPE",
    "UC0",
    "UC1",
    "GUC0",
    "GUC1",
    "TM",
    "GTM",
    "LAM",
    "RHO0",
    "RHO1",
    "MU0",
    "MU1",
    "P0",
    "P1",
    "Q0",
    "Q10",
    "Q1",
    "VH",
    "AM0",
    "AM1",
    // integers
    "GSTART",
    "GPAD",
    "GCON",
    "CONLIST",
    "CSTART",
    "CEND",
    "PSTART",
    "PEND",
    "PST",
    "PSH",
    "TOFF",
    "STPAD",
    "MPAD",
    "MCON",
    "GBLK",
    // state
    "SQ",
    "SV",
    "SFQ",
    "SFV",
    "SVBT",
    "SSRC",
    "SDD",
    "SREA",
    "SREA2",
    "SSRC2",
    "SDD2",
    "SA0",
    "SA1",
    "SA0B",
    "SA1B",
];

pub fn slot(name: &str) -> usize {
    PARAMS
        .iter()
        .position(|p| *p == name)
        .expect("parameter slot")
}

/// `#define P_<NAME> <index>` for every slot.
pub fn defines() -> String {
    PARAMS
        .iter()
        .enumerate()
        .map(|(i, p)| format!("#define P_{p} {i}\n"))
        .collect()
}

#[derive(Default)]
struct Builder<T> {
    data: Vec<T>,
}
impl<T: Copy + Default> Builder<T> {
    fn push(&mut self, params: &mut [i32], name: &str, values: &[T]) {
        params[slot(name)] = self.data.len() as i32;
        self.data.extend_from_slice(values);
        // keep every array 4-aligned
        while !self.data.len().is_multiple_of(4) {
            self.data.push(T::default());
        }
    }
}

pub struct Packed {
    pub params: Vec<i32>,
    pub consts: Vec<f64>,
    pub ints: Vec<i32>,
    pub damper: Vec<f64>,
    /// `sustain.to_bits()` for which the per-pad prefix (`..P0`) of `damper` is already packed.
    pub damper_pad_sustain: Option<u64>,
    pub state_len: usize,
    pub group_blocks: usize,
    pub board_blocks: usize,
}

/// Warps per block (FS_PIANO_GPU_WARPS, default 8).
pub fn warps() -> usize {
    std::env::var("FS_PIANO_GPU_WARPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|w| [4, 8, 16, 32].contains(w))
        .unwrap_or(8)
}
pub fn threads() -> usize {
    32 * warps()
}

/// Group blocks and board blocks within `budget` co-resident blocks: one bridge group per block when
/// they fit, otherwise the lightest adjacent pairs share a block; board warps take one or two rows.
/// Returns the group block boundaries (in groups), the board block count and rows per warp.
fn assign(p: &Program, budget: usize) -> Result<(Vec<usize>, usize, usize), String> {
    let (ng, r, w) = (p.ng, p.r, warps());
    let mut bounds: Vec<usize> = (0..=ng).collect();
    if ng + r.div_ceil(w) <= budget {
        return Ok((bounds, r.div_ceil(w), 1));
    }
    let bb = r.div_ceil(2 * w);
    let gb = budget.saturating_sub(bb);
    if gb == 0 || ng > 2 * gb {
        return Err(format!(
            "{ng} bridge groups and {r} board rows do not fit {budget} co-resident blocks"
        ));
    }
    let weight = |g: usize| {
        let (s, e) = p.group_modes[g];
        let (pb, pe) = p.group_pads[g];
        (e - s)
            + p.pads[pb..pe]
                .iter()
                .map(|x| x.stations() * x.len())
                .sum::<usize>()
                / 4
    };
    let mut pairs: Vec<(usize, usize)> = (0..ng.saturating_sub(1))
        .map(|g| (weight(g) + weight(g + 1), g))
        .collect();
    pairs.sort();
    let mut merged = vec![false; ng];
    let mut need = ng - gb;
    for (_, g) in pairs {
        if need == 0 {
            break;
        }
        if merged[g] || merged[g + 1] {
            continue;
        }
        merged[g] = true;
        merged[g + 1] = true;
        need -= 1;
        bounds.retain(|&b| b != g + 1);
    }
    if need > 0 {
        return Err("could not pair enough bridge groups".into());
    }
    Ok((bounds, bb, 2))
}

pub fn pack(p: &Program, budget: usize) -> Result<Packed, String> {
    let (n, r, ng, np, nc) = (p.n, p.r, p.ng, p.np(), p.contacts.len());
    let (bounds, board_blocks, rpw) = assign(p, budget)?;
    let group_blocks = bounds.len() - 1;
    let mut params = vec![0i32; PARAMS.len()];
    params[slot("N")] = n as i32;
    params[slot("R")] = r as i32;
    params[slot("NG")] = ng as i32;
    params[slot("NP")] = np as i32;
    params[slot("NC")] = nc as i32;
    params[slot("GROUP_BLOCKS")] = group_blocks as i32;
    params[slot("BOARD_BLOCKS")] = board_blocks as i32;
    params[slot("RPW")] = rpw as i32;
    let block_pads = |b: usize| p.group_pads[bounds[b + 1] - 1].1 - p.group_pads[bounds[b]].0;
    let block_stations = |b: usize| {
        p.pads[p.group_pads[bounds[b]].0..p.group_pads[bounds[b + 1] - 1].1]
            .iter()
            .map(|x| x.stations())
            .sum::<usize>()
    };
    for b in 0..group_blocks {
        if block_pads(b) > warps() {
            return Err(format!(
                "a block has {} damper pads, more than its {} warps",
                block_pads(b),
                warps()
            ));
        }
        if block_stations(b) > threads() {
            return Err("a block has more damper stations than threads".into());
        }
    }
    if let Some(pad) = p.pads.iter().position(|x| x.stations() > 32) {
        return Err(format!("damper pad {pad} has more than 32 stations"));
    }
    let mut c = Builder::<f64>::default();
    let sld: Vec<f64> = (0..n)
        .map(|k| p.duration * (p.mass[k] + p.strain[k]) * p.inverse[k])
        .collect();
    let slb: Vec<f64> = (0..n)
        .map(|k| {
            p.duration
                * (p.mass[k] * p.cross[k] + p.strain[k] * (p.cross[k] - p.beta[k]))
        })
        .collect();
    let sbinv: Vec<f64> = (0..n)
        .map(|k| p.strain[k] * p.beta[k] * p.inverse[k])
        .collect();
    for (name, v) in [
        ("QQ", &p.qq),
        ("QV", &p.qv),
        ("VQ", &p.vq),
        ("VV", &p.vv),
        ("BQ", &p.bq),
        ("BV", &p.bv),
        ("OM2", &p.omega2),
        ("A", &p.a),
        ("HAM", &p.hammer),
        ("CROSS", &p.cross),
        ("SLD", &sld),
        ("SLB", &slb),
        ("SBINV", &sbinv),
    ] {
        c.push(&mut params, name, v);
    }
    let mats: [(&str, &Mat); 17] = [
        ("GM", &p.gm),
        ("R1", &p.r1),
        ("R2", &p.r2),
        ("R3", &p.r3),
        ("R4", &p.r4),
        ("R5", &p.r5),
        ("R6", &p.r6),
        ("K1", &p.k1),
        ("K2", &p.k2),
        ("K3", &p.k3),
        ("K4", &p.k4),
        ("K5", &p.k5),
        ("K6", &p.k6),
        ("K7", &p.k7),
        ("E2", &p.e2),
        ("E3", &p.e3),
        ("GT", &p.gt),
    ];
    for (name, m) in mats {
        c.push(&mut params, name, &m.data);
    }
    c.push(
        &mut params,
        "CLIFT",
        &p.contacts.iter().map(|x| x.lift).collect::<Vec<_>>(),
    );
    let mut i = Builder::<i32>::default();
    let gstart: Vec<i32> = p
        .group_modes
        .iter()
        .map(|g| g.0 as i32)
        .chain([n as i32])
        .collect();
    i.push(&mut params, "GSTART", &gstart);
    let gpad: Vec<i32> = p
        .group_pads
        .iter()
        .map(|g| g.0 as i32)
        .chain([np as i32])
        .collect();
    i.push(&mut params, "GPAD", &gpad);
    let mut gcon = vec![0i32];
    let mut conlist = Vec::new();
    for list in &p.group_contacts {
        conlist.extend(list.iter().map(|&x| x as i32));
        gcon.push(conlist.len() as i32);
    }
    i.push(&mut params, "GCON", &gcon);
    i.push(&mut params, "CONLIST", &conlist);
    i.push(
        &mut params,
        "CSTART",
        &p.contacts
            .iter()
            .map(|x| x.modes.0 as i32)
            .collect::<Vec<_>>(),
    );
    i.push(
        &mut params,
        "CEND",
        &p.contacts
            .iter()
            .map(|x| x.modes.1 as i32)
            .collect::<Vec<_>>(),
    );
    i.push(
        &mut params,
        "PSTART",
        &p.pads.iter().map(|x| x.modes.0 as i32).collect::<Vec<_>>(),
    );
    i.push(
        &mut params,
        "PEND",
        &p.pads.iter().map(|x| x.modes.1 as i32).collect::<Vec<_>>(),
    );
    let mut pst = vec![0i32];
    let mut psh = Vec::new();
    let mut shape_len = 0usize;
    for pad in &p.pads {
        pst.push(pst.last().unwrap() + pad.stations() as i32);
        psh.push(shape_len as i32);
        shape_len += pad.shape.len();
    }
    i.push(&mut params, "PST", &pst);
    i.push(&mut params, "PSH", &psh);
    let mut toff = Vec::new();
    let mut acc = 0usize;
    for pad in &p.pads {
        toff.push(acc as i32);
        acc += pad.stations() * pad.stations();
    }
    i.push(&mut params, "TOFF", &toff);
    let stpad: Vec<i32> = p
        .pads
        .iter()
        .enumerate()
        .flat_map(|(k, pad)| std::iter::repeat_n(k as i32, pad.stations()))
        .collect();
    i.push(&mut params, "STPAD", &stpad);
    let mut mpad = vec![-1i32; n];
    for (k, pad) in p.pads.iter().enumerate() {
        for x in &mut mpad[pad.modes.0..pad.modes.1] {
            *x = k as i32;
        }
    }
    i.push(&mut params, "MPAD", &mpad);
    let mut mcon = vec![-1i32; n];
    for b in 0..group_blocks {
        let cb = gcon[bounds[b]] as usize;
        let ce = gcon[bounds[b + 1]] as usize;
        for (loc, &c) in conlist[cb..ce].iter().enumerate() {
            let contact = &p.contacts[c as usize];
            for x in &mut mcon[contact.modes.0..contact.modes.1] {
                *x = loc as i32;
            }
        }
    }
    i.push(&mut params, "MCON", &mcon);
    i.push(
        &mut params,
        "GBLK",
        &bounds.iter().map(|&b| b as i32).collect::<Vec<_>>(),
    );
    let maxg = (0..group_blocks)
        .map(|b| p.group_modes[bounds[b + 1] - 1].1 - p.group_modes[bounds[b]].0)
        .max()
        .unwrap_or(0);
    let maxs = (0..group_blocks).map(block_stations).max().unwrap_or(0);
    params[slot("MAXG")] = maxg.max(1) as i32;
    params[slot("MAXS")] = maxs.max(1) as i32;
    // state
    let mut state_len = 0usize;
    for (name, len) in [
        ("SQ", n + r),
        ("SV", n + r),
        ("SFQ", n + r),
        ("SFV", n + r),
        ("SVBT", r),
        ("SSRC", ng),
        ("SDD", ng),
        ("SREA", ng),
        ("SREA2", ng),
        ("SSRC2", ng),
        ("SDD2", ng),
        ("SA0", np),
        ("SA1", np),
        ("SA0B", np),
        ("SA1B", np),
    ] {
        params[slot(name)] = state_len as i32;
        state_len += len.div_ceil(4) * 4;
    }
    let mut packed = Packed {
        params,
        consts: c.data,
        ints: i.data,
        damper: Vec::new(),
        damper_pad_sustain: None,
        state_len,
        group_blocks,
        board_blocks,
    };
    pack_dampers(p, &mut packed);
    Ok(packed)
}

/// The damper reals (they change with the pedal and the lifted courses); also sets the DAMP flag.
/// Returns the offset in `packed.damper` from which data changed (`0` if per-pad data changed,
/// or `params[slot("P0")]` if only lifted courses changed so the GPU upload can skip the static prefix).
pub fn pack_dampers(p: &Program, packed: &mut Packed) -> usize {
    let np = p.np();
    let r = p.r;
    let dm = &p.dampers;
    let reuse_prefix = packed.damper_pad_sustain.is_some()
        && packed.damper_pad_sustain == p.pad_sustain_bits
        && !packed.damper.is_empty();
    let params = &mut packed.params;
    let mut d = if reuse_prefix {
        let p0_off = params[slot("P0")] as usize;
        let mut data = std::mem::take(&mut packed.damper);
        data.truncate(p0_off);
        Builder { data }
    } else {
        let mut b = Builder::<f64>::default();
        b.push(
            params,
            "C00",
            &p.pads.iter().map(|x| x.half.c00).collect::<Vec<_>>(),
        );
        b.push(
            params,
            "C01",
            &p.pads.iter().map(|x| x.half.c01).collect::<Vec<_>>(),
        );
        b.push(
            params,
            "C11",
            &p.pads.iter().map(|x| x.half.c11).collect::<Vec<_>>(),
        );
        let cat = |f: &dyn Fn(&crate::plan::Pad) -> Vec<f64>| {
            p.pads.iter().flat_map(f).collect::<Vec<f64>>()
        };
        b.push(params, "SHAPE", &cat(&|x| x.shape.clone()));
        b.push(params, "UC0", &cat(&|x| x.half.uc0.clone()));
        b.push(params, "UC1", &cat(&|x| x.half.uc1.clone()));
        b.push(params, "GUC0", &cat(&|x| x.half.guc0.clone()));
        b.push(params, "GUC1", &cat(&|x| x.half.guc1.clone()));
        // single-barrier half-step chains (column-major stations^2 for coalesced GPU loads)
        b.push(params, "TM", &cat(&|x| x.half.t_col.clone()));
        b.push(params, "GTM", &cat(&|x| x.half.gt_col.clone()));
        b.push(params, "LAM", &cat(&|x| x.half.lam_col.clone()));
        b.push(params, "RHO0", &cat(&|x| x.half.rho0.clone()));
        b.push(params, "RHO1", &cat(&|x| x.half.rho1.clone()));
        b.push(params, "MU0", &cat(&|x| x.half.mu0.clone()));
        b.push(params, "MU1", &cat(&|x| x.half.mu1_tilde.clone()));
        b
    };
    let changed_from = if reuse_prefix { d.data.len() } else { 0 };
    // the same sizes whether or not any pad is engaged, so a reload never reallocates
    let get = |m: &Mat, len: usize| {
        if dm.any {
            m.data.clone()
        } else {
            vec![0.0; len]
        }
    };
    d.push(params, "P0", &get(&dm.p[0], np * r));
    d.push(params, "P1", &get(&dm.p1_hat, np * r));
    d.push(params, "Q0", &get(&dm.q[0], np * np));
    d.push(params, "Q10", &get(&dm.q10_hat, np * np));
    d.push(params, "Q1", &get(&dm.q[1], np * np));
    d.push(params, "VH", &get(&dm.v_hat, r * r));
    d.push(params, "AM0", &get(&dm.a0_hat, r * np));
    d.push(params, "AM1", &get(&dm.a[1], r * np));
    params[slot("DAMP")] = p.dampers.any as i32;
    packed.damper = d.data;
    packed.damper_pad_sustain = p.pad_sustain_bits;
    changed_from
}

/// Reals of threadgroup memory per block: group blocks hold string velocities, station speeds/changes,
/// and 2*NT multi-warp chain / superposition cache; board blocks reuse the front of `tmem` for
/// `r + max(3*ng, 2*np)` cached coherent inputs; both end with 8*NW warp reduction sums.
pub fn threadgroup_reals(p: &Packed) -> usize {
    let at = |s: &str| p.params[slot(s)] as usize;
    let group = at("MAXG") + at("MAXS") + 2 * threads();
    let board = at("R") + (3 * at("NG")).max(2 * at("NP"));
    (group.max(board) + 8 * warps()).div_ceil(2) * 2
}

/// The pads' active flags (an inactive pad's chain and superposition are skipped).
pub fn active_flags(p: &Program) -> Vec<i32> {
    let mut v: Vec<i32> = (0..p.np())
        .map(|i| p.dampers.active.get(i).copied().unwrap_or(false) as i32)
        .collect();
    while !v.len().is_multiple_of(4) || v.is_empty() {
        v.push(0);
    }
    v
}

/// f64 -> double-float (hi, lo) pairs for a GPU without FP64.
#[cfg(target_os = "macos")]
pub fn to_df64(x: &[f64]) -> Vec<[f32; 2]> {
    x.iter()
        .map(|&v| {
            let hi = v as f32;
            [hi, (v - f64::from(hi)) as f32]
        })
        .collect()
}
#[cfg(target_os = "macos")]
pub fn from_df64(x: &[[f32; 2]], out: &mut [f64]) {
    for (o, v) in out.iter_mut().zip(x) {
        *o = f64::from(v[0]) + f64::from(v[1]);
    }
}
