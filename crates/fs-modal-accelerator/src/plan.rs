//! Contact-free mechanics of modal groups on a moving support, lowered for parallel hardware.
//!
//! One step of `Instrument::step_linear_reference` (damp, predict, finish with zero contact force,
//! commit, damp) is linear in the bank state. Its work splits into items that own their data:
//!
//! * a **group** item per bridge group (`Bank::groups`, strings sharing one bridge row): its string
//!   modes, its strings' damper pads and their contact sites;
//! * a **board** item per loaded-board coordinate.
//!
//! Items meet only through small vectors (per group: bridge sources and reactions; per pad: the board
//! amount a damper chain moved). Every coupling between them is a product with a matrix composed here
//! from the bank's own operators (`BankImage`, `DamperImage`), so each phase is one dot product per item
//! and a step needs 7 grid-wide barriers with dampers engaged, 3 without. In exact arithmetic the step
//! equals the CPU's; the rounding differs. `emulate.rs` runs these phases on the CPU, and the GPU
//! kernels run the same phases.
//!
//! Notation (all from the CPU code): `Gm` the group bridge rows (ng x r), `Sl^-1` the string-loss board
//! Schur inverse, `S^-1` the bank's Schur inverse, `F` the board half-step damping flow, `c_g` the string
//! loss's board reaction per unit bridge speed. A string-loss pass maps the board velocity to
//! `E1 v_b + E2 src + E3 d` where per group `src_g = sum cross_k v_k`, `d_g = sum strain_k beta_k inverse_k v_k`,
//! and gives each group the bridge speed `b_g = R1 v_b + R2 src`.
use crate::image::{BankImage, DamperImage, PadImage};

/// A row-major matrix.
#[derive(Clone, Debug, Default)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}
impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }
    fn from(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, String> {
        if data.len() != rows * cols {
            return Err("matrix image has the wrong size".into());
        }
        Ok(Self { rows, cols, data })
    }
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn mul_upper_left(&self, b: &Mat) -> Mat {
        assert_eq!(self.cols, b.rows);
        let mut out = Mat::zeros(self.rows, b.cols);
        for i in 0..self.rows {
            let o = &mut out.data[i * b.cols..(i + 1) * b.cols];
            let start = (i + 1).min(self.cols);
            for (off, &a) in self.row(i)[start..].iter().enumerate() {
                if a == 0.0 {
                    continue;
                }
                let k = start + off;
                for (x, &y) in o.iter_mut().zip(b.row(k)) {
                    *x += a * y;
                }
            }
        }
        out
    }
    fn mul(&self, b: &Mat) -> Mat {
        assert_eq!(self.cols, b.rows);
        let mut out = Mat::zeros(self.rows, b.cols);
        for i in 0..self.rows {
            let o = &mut out.data[i * b.cols..(i + 1) * b.cols];
            for (k, &a) in self.row(i).iter().enumerate() {
                if a == 0.0 {
                    continue;
                }
                for (x, &y) in o.iter_mut().zip(b.row(k)) {
                    *x += a * y;
                }
            }
        }
        out
    }
    fn transpose(&self) -> Mat {
        let mut out = Mat::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }
    /// diag(d) * self
    fn scale_rows(&self, d: &[f64]) -> Mat {
        let mut out = self.clone();
        for (i, &s) in d.iter().enumerate() {
            for x in &mut out.data[i * self.cols..(i + 1) * self.cols] {
                *x *= s;
            }
        }
        out
    }
    fn add(&self, b: &Mat, s: f64) -> Mat {
        let mut out = self.clone();
        for (x, y) in out.data.iter_mut().zip(&b.data) {
            *x += s * y;
        }
        out
    }
    fn scaled(&self, s: f64) -> Mat {
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|x| x * s).collect(),
        }
    }
    pub fn dot_row(&self, i: usize, x: &[f64]) -> f64 {
        self.row(i).iter().zip(x).map(|(a, b)| a * b).sum()
    }
}

/// A damper pad: its string's modes, its quadrature stations and its unit responses per direction.
#[derive(Clone, Debug)]
pub struct Pad {
    pub group: usize,
    pub course: usize,
    pub modes: (usize, usize),
    support_norm2: f64,
    /// station-major: stations x modes
    pub shape: Vec<f64>,
    pub lift: Vec<f64>,
    pub norm: Vec<f64>,
    pub factor: Vec<f64>,
    /// per direction: alpha, loss, speed and change (stations, in pass order)
    pub alpha: [f64; 2],
    pub unit_loss: [f64; 2],
    pub speed: [Vec<f64>; 2],
    pub change: [Vec<f64>; 2],
    /// station Gram matrix s_i . s_j + |b|^2 lift_i lift_j (stations x stations, static)
    pub h: Vec<f64>,
    /// the shapes' own Gram matrix s_i . s_j (static): a change sum_i d_i s_i of the string velocities
    /// moves the station speeds u = S' v by G d
    pub gram: Vec<f64>,
    /// per direction, each station's change in the unit response (station-indexed): w = S uc
    pub uc: [Vec<f64>; 2],
    /// per direction, the chain as matrices (`ChainOp`), for the present pedal
    pub op: [ChainOp; 2],
    /// single-barrier composed half-step (`dir 0` followed by `dir 1`), column-major matrices
    pub half: HalfPad,
}

/// One damper half-step (`dir 0` followed by `dir 1`) composed per pad for single-barrier execution.
/// Matrices `t_col`, `gt_col`, `lam_col` are stored column-major (`[col * ns + row]`) so GPU lane
/// `row` reads contiguous memory for every shuffled station `col`.
#[allow(dead_code)] // gpu-only fields are unused when built with --no-default-features
#[derive(Clone, Debug, Default)]
pub struct HalfPad {
    pub t_col: Vec<f64>,
    pub gt_col: Vec<f64>,
    pub lam_col: Vec<f64>,
    pub mu0: Vec<f64>,
    pub mu1_tilde: Vec<f64>,
    pub rho0: Vec<f64>,
    pub rho1: Vec<f64>,
    pub uc0: Vec<f64>,
    pub guc0: Vec<f64>,
    pub uc1: Vec<f64>,
    pub guc1: Vec<f64>,
    pub gamma: f64,
    pub c00: f64,
    pub c01: f64,
    pub c11: f64,
}

/// One damper chain from a zero bridge speed, exactly, as products: with u_i = s_i . v (station i's
/// speed from the string velocities it starts from), the chain's station changes are c = T u, it leaves
/// v + sum_i c_i s_i, moves the board by mu . u, and has loss u' Lambda u and cross term rho . u with
/// the unit response. Station-indexed; T is triangular in the direction's pass order.
#[derive(Clone, Debug, Default)]
pub struct ChainOp {
    pub t: Vec<f64>,
    pub lambda: Vec<f64>,
    pub rho: Vec<f64>,
    pub mu: Vec<f64>,
    /// G T and G uc: what the chain's changes and the unit response do to the station speeds
    pub gt: Vec<f64>,
    pub guc: Vec<f64>,
}

impl Pad {
    /// The chain of direction `dir` as a `ChainOp` (`factor`, `speed`, `change` must be current).
    ///
    /// Station i's speed is u_i + sum over the stations j before it of H_ij c_j (the string modes and
    /// the own bridge speed the earlier changes left), and c_i = f_i speed_i. So (I - F H~) c = F u with
    /// H~ the part of H before each station, T = (I - F H~)^-1 F, speed = (I + H~ T) u, and the chain's
    /// loss sum(-c_i speed_i - c_i^2 norm_i / 2) and cross term are quadratic and linear forms in u.
    pub fn chain_op(&self, dir: usize) -> ChainOp {
        let ns = self.stations();
        let order: Vec<usize> = if dir == 0 {
            (0..ns).collect()
        } else {
            (0..ns).rev().collect()
        };
        let mut before = vec![false; ns * ns];
        for (t, &i) in order.iter().enumerate() {
            for &j in &order[..t] {
                before[i * ns + j] = true;
            }
        }
        let hm: Vec<f64> = (0..ns * ns)
            .map(|x| if before[x] { self.h[x] } else { 0.0 })
            .collect();
        let mut t = vec![0.0; ns * ns];
        for (k, &i) in order.iter().enumerate() {
            let mut row = vec![0.0; ns];
            row[i] = 1.0;
            for &j in &order[..k] {
                let hij = hm[i * ns + j];
                if hij == 0.0 {
                    continue;
                }
                for x in 0..ns {
                    row[x] += hij * t[j * ns + x];
                }
            }
            for x in 0..ns {
                t[i * ns + x] = self.factor[i] * row[x];
            }
        }
        // speed map (I + H~ T)
        let mut sp = vec![0.0; ns * ns];
        for i in 0..ns {
            sp[i * ns + i] = 1.0;
            for j in 0..ns {
                let hij = hm[i * ns + j];
                if hij == 0.0 {
                    continue;
                }
                for x in 0..ns {
                    sp[i * ns + x] += hij * t[j * ns + x];
                }
            }
        }
        let (mut us, mut uc) = (vec![0.0; ns], vec![0.0; ns]);
        for (k, &i) in order.iter().enumerate() {
            us[i] = self.speed[dir][k];
            uc[i] = self.change[dir][k];
        }
        let mut lambda = vec![0.0; ns * ns];
        let (mut rho, mut mu) = (vec![0.0; ns], vec![0.0; ns]);
        for x in 0..ns {
            for y in 0..ns {
                let mut acc = 0.0;
                for i in 0..ns {
                    acc += -t[i * ns + x] * sp[i * ns + y]
                        - 0.5 * t[i * ns + x] * self.norm[i] * t[i * ns + y];
                }
                lambda[x * ns + y] = acc;
            }
            for i in 0..ns {
                rho[x] += -t[i * ns + x] * us[i]
                    - sp[i * ns + x] * uc[i]
                    - t[i * ns + x] * uc[i] * self.norm[i];
                mu[x] += t[i * ns + x] * self.lift[i];
            }
        }
        for x in 0..ns {
            for y in x + 1..ns {
                let a = 0.5 * (lambda[x * ns + y] + lambda[y * ns + x]);
                lambda[x * ns + y] = a;
                lambda[y * ns + x] = a;
            }
        }
        ChainOp {
            t,
            lambda,
            rho,
            mu,
            gt: Vec::new(),
            guc: Vec::new(),
        }
    }

    /// Compose `dir 0` followed by `dir 1` into one single-barrier half-step operator (`HalfPad`).
    /// Requires `op[0]`, `op[1]`, `uc[0]`, `uc[1]` (including `gt` and `guc`) to be current.
    pub fn half_pad(&self) -> HalfPad {
        let ns = self.stations();
        let (op0, op1, gram) = (&self.op[0], &self.op[1], &self.gram);
        let mut m0 = vec![0.0; ns * ns];
        for i in 0..ns {
            for j in 0..ns {
                m0[i * ns + j] = op0.gt[i * ns + j] + if i == j { 1.0 } else { 0.0 };
            }
        }
        let g0 = &op0.guc;
        let mut t_hat = vec![0.0; ns * ns];
        for i in 0..ns {
            for x in 0..ns {
                let mut acc = op0.t[i * ns + x];
                for y in 0..ns {
                    acc += op1.t[i * ns + y] * m0[y * ns + x];
                }
                t_hat[i * ns + x] = acc;
            }
        }
        let mut gt_hat = vec![0.0; ns * ns];
        for i in 0..ns {
            for x in 0..ns {
                let mut acc = 0.0;
                for y in 0..ns {
                    acc += gram[i * ns + y] * t_hat[y * ns + x];
                }
                gt_hat[i * ns + x] = acc;
            }
        }
        let mut lam1_m0 = vec![0.0; ns * ns];
        for i in 0..ns {
            for y in 0..ns {
                let mut acc = 0.0;
                for j in 0..ns {
                    acc += op1.lambda[i * ns + j] * m0[j * ns + y];
                }
                lam1_m0[i * ns + y] = acc;
            }
        }
        let mut lam_hat = vec![0.0; ns * ns];
        for x in 0..ns {
            for y in 0..ns {
                let mut acc = op0.lambda[x * ns + y];
                for i in 0..ns {
                    acc += m0[i * ns + x] * lam1_m0[i * ns + y];
                }
                lam_hat[x * ns + y] = acc;
            }
        }
        for x in 0..ns {
            for y in x + 1..ns {
                let a = 0.5 * (lam_hat[x * ns + y] + lam_hat[y * ns + x]);
                lam_hat[x * ns + y] = a;
                lam_hat[y * ns + x] = a;
            }
        }
        // Transpose all three ns x ns matrices to column-major `[col * ns + row]` for coalesced GPU loads.
        let mut t_col = vec![0.0; ns * ns];
        let mut gt_col = vec![0.0; ns * ns];
        let mut lam_col = vec![0.0; ns * ns];
        for row in 0..ns {
            for col in 0..ns {
                t_col[col * ns + row] = t_hat[row * ns + col];
                gt_col[col * ns + row] = gt_hat[row * ns + col];
                lam_col[col * ns + row] = lam_hat[row * ns + col];
            }
        }
        let mut lam1_g0 = vec![0.0; ns];
        for i in 0..ns {
            lam1_g0[i] = (0..ns).map(|j| op1.lambda[i * ns + j] * g0[j]).sum();
        }
        let mut mu1_tilde = vec![0.0; ns];
        let mut rho0 = vec![0.0; ns];
        let mut rho1 = vec![0.0; ns];
        for x in 0..ns {
            mu1_tilde[x] = (0..ns).map(|i| m0[i * ns + x] * op1.mu[i]).sum();
            rho0[x] = op0.rho[x] + 2.0 * (0..ns).map(|i| m0[i * ns + x] * lam1_g0[i]).sum::<f64>();
            rho1[x] = (0..ns).map(|i| m0[i * ns + x] * op1.rho[i]).sum();
        }
        let mut uc0 = vec![0.0; ns];
        for i in 0..ns {
            uc0[i] = self.uc[0][i] + (0..ns).map(|y| op1.t[i * ns + y] * g0[y]).sum::<f64>();
        }
        let mut guc0 = vec![0.0; ns];
        for i in 0..ns {
            guc0[i] = (0..ns).map(|y| gram[i * ns + y] * uc0[y]).sum();
        }
        let gamma: f64 = op1.mu.iter().zip(g0).map(|(a, b)| a * b).sum();
        let c00 = self.unit_loss[0] + g0.iter().zip(&lam1_g0).map(|(a, b)| a * b).sum::<f64>();
        let c01: f64 = op1.rho.iter().zip(g0).map(|(a, b)| a * b).sum();
        let c11 = self.unit_loss[1];
        HalfPad {
            t_col,
            gt_col,
            lam_col,
            mu0: op0.mu.clone(),
            mu1_tilde,
            rho0,
            rho1,
            uc0,
            guc0,
            uc1: self.uc[1].clone(),
            guc1: op1.guc.clone(),
            gamma,
            c00,
            c01,
            c11,
        }
    }
}
impl Pad {
    /// A load change may alter only the resistance and the unit responses.
    /// Refreshing the rows in isolation would invalidate every condensed matrix.
    fn accepts(&self, image: &PadImage, support: &[f64]) -> bool {
        let ns = self.stations();
        self.course == image.actuator
            && self.modes == (image.modes.start, image.modes.end)
            && image.support == support
            && image.support_norm2 == self.support_norm2
            && image.lift == self.lift
            && image.norm == self.norm
            && image.shape.len() == ns
            && image.shape.iter().all(|row| row.len() == self.len())
            && image.shape.iter().flatten().eq(self.shape.iter())
            && image.factor.len() == ns
            && image.factor.iter().all(|x| x.is_finite())
            && image.unit.iter().all(|u| {
                u.speed.len() == ns && u.change.len() == ns
                    && u.alpha.is_finite() && u.loss.is_finite()
                    && u.speed.iter().chain(&u.change).all(|x| x.is_finite())
            })
    }

    pub fn stations(&self) -> usize {
        self.lift.len()
    }
    pub fn len(&self) -> usize {
        self.modes.1 - self.modes.0
    }
}

/// The damper operators for one pedal value and one set of lifted courses.
#[derive(Clone, Debug, Default)]
pub struct Dampers {
    pub active: Vec<bool>,
    pub any: bool,
    /// per direction: beta = P v_b + Q a (np x r, np x np); new board = V v_b + A a (r x r, r x np)
    pub p: [Mat; 2],
    pub q: [Mat; 2],
    pub v: [Mat; 2],
    pub a: [Mat; 2],
    /// single-barrier composed half-step (`dir 0` followed by `dir 1`) global operators:
    /// beta0 = p[0] v_b + q[0] a0; beta1 = p1_hat v_b + q10_hat a0 + q[1] a1_tilde;
    /// v_b' = v_hat v_b + a0_hat a0 + a[1] a1_tilde
    pub p1_hat: Mat,
    pub q10_hat: Mat,
    pub v_hat: Mat,
    pub a0_hat: Mat,
}

#[derive(Clone, Debug)]
pub struct Contact {
    pub modes: (usize, usize),
    pub lift: f64,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub n: usize,
    pub r: usize,
    pub ng: usize,
    /// per coordinate (string modes, then board)
    pub qq: Vec<f64>,
    pub qv: Vec<f64>,
    pub vq: Vec<f64>,
    pub vv: Vec<f64>,
    pub bq: Vec<f64>,
    pub bv: Vec<f64>,
    pub omega2: Vec<f64>,
    /// per string mode
    pub a: Vec<f64>,
    pub beta: Vec<f64>,
    pub hammer: Vec<f64>,
    pub inverse: Vec<f64>,
    pub cross: Vec<f64>,
    pub mass: Vec<f64>,
    pub strain: Vec<f64>,
    pub duration: f64,
    /// per group: string-mode range and bridge row
    pub group_modes: Vec<(usize, usize)>,
    pub gm: Mat,
    pub r1: Mat,
    pub r2: Mat,
    pub r3: Mat,
    pub r4: Mat,
    pub r5: Mat,
    pub r6: Mat,
    pub k1: Mat,
    pub k2: Mat,
    pub k3: Mat,
    pub k4: Mat,
    pub k5: Mat,
    pub k6: Mat,
    pub k7: Mat,
    pub e2: Mat,
    pub e3: Mat,
    pub gt: Mat,
    pub contacts: Vec<Contact>,
    /// board displacement response per unit contact force (nc x r), for `ContactBank::finish`
    pub contact_response: Mat,
    /// physical board stiffness matrix (r x r), for `ContactBank::energy_j`
    pub physical_board_k: Mat,
    pub pads: Vec<Pad>,
    /// per group: its pads (contiguous) and its contacts
    pub group_pads: Vec<(usize, usize)>,
    pub group_contacts: Vec<Vec<usize>>,
    pub gram: Mat,
    pub dampers: Dampers,
    /// `sustain.to_bits()` for which `pads[..].op` and `pads[..].half` are currently built.
    pub pad_sustain_bits: Option<u64>,
}

impl Program {
    /// Prepare the fixed geometry and contact probes. When dampers are present
    /// they begin disengaged. Call `set_dampers` before advancing a loaded system.
    pub fn new(bank: &BankImage, dampers: Option<&DamperImage>) -> Result<Self, String> {
        let (n, r) = (bank.n, bank.r);
        let ng = bank.groups.len();
        let dimension = n.checked_add(r).ok_or("modal dimension overflow")?;
        if bank.transition.len() != dimension
            || bank.modes.len() != n
            || bank.omega2.len() != n + r
            || bank.q.len() != n + r
            || bank.v.len() != n + r
            || Some(bank.schur_inverse.len()) != r.checked_mul(r)
            || bank.transition[n..].iter().any(|row| !(row[4] > 0.0 && row[4].is_finite()))
            || bank.contact_ports.iter().any(|&i| i >= bank.ports.len())
        {
            return Err("bank image dimensions disagree".into());
        }
        let col = |i: usize| bank.transition.iter().map(|t| t[i]).collect::<Vec<f64>>();
        let (qq, qv, vq, vv, bq, bv) = (col(0), col(1), col(2), col(3), col(4), col(5));
        // groups: contiguous strings with contiguous modes, one bridge row
        let mut group_modes = Vec::with_capacity(ng);
        let mut gm = Mat::zeros(ng, r);
        let mut string_group = vec![usize::MAX; bank.ports.len()];
        let mut next = 0;
        let mut next_port = 0;
        for (g, range) in bank.groups.iter().enumerate() {
            if range.start != next_port || range.is_empty() || range.end > bank.ports.len() {
                return Err("groups must cover the ports contiguously".into());
            }
            next_port = range.end;
            let first = &bank.ports[range.start];
            if first.support.len() != r {
                return Err("bridge row length".into());
            }
            gm.data[g * r..(g + 1) * r].copy_from_slice(&first.support);
            let start = first.modes.start;
            let mut end = start;
            for si in range.clone() {
                let s = &bank.ports[si];
                if s.modes.start != end || s.modes.end < end || s.modes.end > n
                    || bank.modes[s.modes.clone()].iter().any(|m| m.port != si)
                {
                    return Err("a bridge group's string modes are not contiguous".into());
                }
                if s.support != first.support {
                    return Err("a bridge group's strings have different bridge rows".into());
                }
                end = s.modes.end;
                string_group[si] = g;
            }
            if start != next {
                return Err("bridge groups do not tile the string modes in order".into());
            }
            next = end;
            group_modes.push((start, end));
        }
        if next != n || next_port != bank.ports.len() {
            return Err("bridge groups do not cover every string mode".into());
        }
        let a: Vec<f64> = bank.modes.iter().map(|m| m.a).collect();
        let beta: Vec<f64> = bank.modes.iter().map(|m| m.beta).collect();
        let hammer: Vec<f64> = bank.modes.iter().map(|m| m.contact_shape).collect();
        // string loss, or the identity pass when none is configured
        let (inverse, cross, mass, strain, drag, duration, sl_inv) = match &bank.drag {
            Some(l) if l.inverse.len() != n || l.cross_response.len() != n
                || l.mass_rate.len() != n || l.strain_rate.len() != n
                || l.endpoint_drag.len() != bank.ports.len() => {
                return Err("moving-support drag dimensions disagree".into());
            }
            Some(l) => (
                l.inverse.clone(),
                l.cross_response.clone(),
                l.mass_rate.clone(),
                l.strain_rate.clone(),
                l.endpoint_drag.clone(),
                l.duration_s,
                Mat::from(r, r, l.schur_inverse.clone())?,
            ),
            None => (
                vec![1.0; n],
                vec![0.0; n],
                vec![0.0; n],
                vec![0.0; n],
                vec![0.0; bank.ports.len()],
                0.0,
                Mat::identity(r),
            ),
        };
        let mut c = vec![0.0; ng];
        for (g, range) in bank.groups.iter().enumerate() {
            for si in range.clone() {
                c[g] += drag[si];
                for k in bank.ports[si].modes.clone() {
                    c[g] -= strain[k] * beta[k] * (cross[k] - beta[k]);
                }
            }
        }
        let flow = match &bank.support_half_damping {
            Some(f) => Mat::from(r, r, f.clone())?,
            None => Mat::identity(r),
        };
        let s_inv = Mat::from(r, r, bank.schur_inverse.clone())?;
        let gt = gm.transpose();
        let r1 = gm.mul(&sl_inv);
        let r2 = r1.mul(&gt);
        let gtc = gt.mul(&Mat::identity(ng).scale_rows(&c));
        let e1 = Mat::identity(r).add(&gtc.mul(&r1), -duration);
        let e2 = gtc.mul(&r2).scaled(-duration);
        let e3 = gt.scaled(duration);
        let k1 = flow.mul(&e1);
        let k2 = flow.mul(&e2);
        let k3 = flow.mul(&e3);
        let inv_bq: Vec<f64> = bq[n..].iter().map(|b| 1.0 / b).collect();
        let k4 = s_inv.transpose().scale_rows(&inv_bq).transpose();
        let k5 = s_inv.mul(&gt);
        let r3 = gm.mul(&k4);
        let r4 = gm.mul(&k5);
        let bv_gt = gt.scale_rows(&bv[n..]);
        let k6 = e1.mul(&flow);
        let k7 = k6.mul(&bv_gt);
        let r5 = r1.mul(&flow);
        let r6 = r5.mul(&bv_gt);
        let mut contacts = Vec::with_capacity(bank.contact_ports.len());
        let mut group_contacts = vec![Vec::new(); ng];
        for (ci, &si) in bank.contact_ports.iter().enumerate() {
            let s = &bank.ports[si];
            let g = string_group[si];
            contacts.push(Contact {
                modes: (s.modes.start, s.modes.end),
                lift: s.contact_lift,
            });
            group_contacts[g].push(ci);
        }
        let contact_response = Mat::from(contacts.len(), r, bank.contact_response.clone())?;
        let physical_board_k = Mat::from(r, r, bank.support_stiffness.clone())?;
        let mut program = Program {
            n,
            r,
            ng,
            qq,
            qv,
            vq,
            vv,
            bq,
            bv,
            omega2: bank.omega2.clone(),
            a,
            beta,
            hammer,
            inverse,
            cross,
            mass,
            strain,
            duration,
            group_modes,
            gm,
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            k1,
            k2,
            k3,
            k4,
            k5,
            k6,
            k7,
            e2,
            e3,
            gt,
            contacts,
            contact_response,
            physical_board_k,
            pads: Vec::new(),
            group_pads: vec![(0, 0); ng],
            group_contacts,
            gram: Mat::zeros(0, 0),
            dampers: Dampers::default(),
            pad_sustain_bits: None,
        };
        if let Some(d) = dampers {
            program.set_pads(bank, d, &string_group)?;
        }
        Ok(program)
    }

    fn set_pads(
        &mut self,
        bank: &BankImage,
        d: &DamperImage,
        string_group: &[usize],
    ) -> Result<(), String> {
        if d.support_start != self.n {
            return Err("damper image addresses another bank".into());
        }
        let np = d.pads.len();
        self.pads.clear();
        let mut last_group = 0;
        for (p, pad) in d.pads.iter().enumerate() {
            let si = bank.modes.get(pad.modes.start).ok_or("pad outside modal bank")?.port;
            let g = string_group[si];
            if g < last_group {
                return Err("damper pads are not in bridge-group order".into());
            }
            last_group = g;
            if bank.ports[si].modes != pad.modes || pad.support != bank.ports[si].support {
                return Err("a damper pad does not match its string".into());
            }
            if self.group_pads[g].1 == 0 {
                self.group_pads[g] = (p, p + 1);
            } else {
                self.group_pads[g].1 = p + 1;
            }
            let m = pad.modes.len();
            let mut shape = Vec::with_capacity(pad.shape.len() * m);
            for s in &pad.shape {
                if s.len() != m {
                    return Err("damper station shape length".into());
                }
                shape.extend_from_slice(s);
            }
            let ns = pad.lift.len();
            if ns == 0 || pad.shape.len() != ns || pad.factor.len() != ns || pad.norm.len() != ns
                || pad.unit.iter().any(|u| u.change.len() != ns || u.speed.len() != ns)
            {
                return Err("pad quadrature dimensions disagree".into());
            }
            let mut gram = vec![0.0; ns * ns];
            for i in 0..ns {
                for j in 0..ns {
                    gram[i * ns + j] = shape[i * m..(i + 1) * m]
                        .iter()
                        .zip(&shape[j * m..(j + 1) * m])
                        .map(|(a, b)| a * b)
                        .sum::<f64>();
                }
            }
            let h = (0..ns * ns)
                .map(|x| gram[x] + pad.support_norm2 * pad.lift[x / ns] * pad.lift[x % ns])
                .collect();
            self.pads.push(Pad {
                h,
                gram,
                uc: [vec![0.0; ns], vec![0.0; ns]],
                op: [ChainOp::default(), ChainOp::default()],
                half: HalfPad::default(),
                group: g,
                course: pad.actuator,
                modes: (pad.modes.start, pad.modes.end),
                support_norm2: pad.support_norm2,
                shape,
                lift: pad.lift.clone(),
                norm: pad.norm.clone(),
                factor: pad.factor.clone(),
                alpha: [pad.unit[0].alpha, pad.unit[1].alpha],
                unit_loss: [pad.unit[0].loss, pad.unit[1].loss],
                speed: [pad.unit[0].speed.clone(), pad.unit[1].speed.clone()],
                change: [pad.unit[0].change.clone(), pad.unit[1].change.clone()],
            });
        }
        // groups without pads keep an empty range at their position
        let mut cursor = 0;
        for g in 0..self.ng {
            if self.group_pads[g].1 == 0 {
                self.group_pads[g] = (cursor, cursor);
            } else {
                cursor = self.group_pads[g].1;
            }
        }
        self.gram = Mat::from(np, np, d.gram.clone())?;
        Ok(())
    }

    /// Refresh the pads' factors and unit responses when `sustain` changes and compose the damper
    /// operators for this set of lifted courses. Passing `d = None` when `sustain` is unchanged
    /// reuses the cached per-pad chains and half-step operators without rebuilding `DamperImage`.
    pub fn set_dampers(
        &mut self,
        d: Option<&DamperImage>,
        lifted: &[bool],
        sustain: f64,
    ) -> Result<(), String> {
        let (r, np) = (self.r, self.pads.len());
        if !(0.0..=1.0).contains(&sustain) {
            return Err("release fraction must be between zero and one".into());
        }
        // Validate the whole image before changing any cached chain. An invalid
        // last pad must leave the preceding ports usable for a retry.
        if let Some(image) = d {
            if image.support_start != self.n || image.gram != self.gram.data
                || image.pads.len() != np
                || self.pads.iter().zip(&image.pads).any(|(p, new)| {
                    !p.accepts(new, self.gm.row(p.group))
                })
            {
                return Err("resistance image is invalid or changes the prepared geometry".into());
            }
        }
        if np == 0 {
            self.dampers = Dampers {
                active: vec![],
                any: false,
                ..Dampers::default()
            };
            return Ok(());
        }
        let sbits = sustain.to_bits();
        if d.is_some() || self.pad_sustain_bits != Some(sbits) {
            let Some(d) = d else {
                return Err("damper image required after sustain change".into());
            };
            for (pad, image) in self.pads.iter_mut().zip(&d.pads) {
                pad.factor.clone_from(&image.factor);
                for dir in 0..2 {
                    pad.alpha[dir] = image.unit[dir].alpha;
                    pad.unit_loss[dir] = image.unit[dir].loss;
                    pad.speed[dir].clone_from(&image.unit[dir].speed);
                    pad.change[dir].clone_from(&image.unit[dir].change);
                }
                pad.op = [pad.chain_op(0), pad.chain_op(1)];
                let ns = pad.stations();
                pad.uc = [
                    pad.change[0].clone(),
                    (0..ns).map(|i| pad.change[1][ns - 1 - i]).collect(),
                ];
                for dir in 0..2 {
                    let (gram, op) = (&pad.gram, &mut pad.op[dir]);
                    op.gt = (0..ns * ns)
                        .map(|x| {
                            (0..ns)
                                .map(|y| gram[(x / ns) * ns + y] * op.t[y * ns + x % ns])
                                .sum()
                        })
                        .collect();
                    op.guc = (0..ns)
                        .map(|i| (0..ns).map(|y| gram[i * ns + y] * pad.uc[dir][y]).sum())
                        .collect();
                }
                pad.half = pad.half_pad();
            }
            self.pad_sustain_bits = Some(sbits);
        }
        let active: Vec<bool> = self
            .pads
            .iter()
            .map(|p| sustain < 1.0 && !lifted.get(p.course).copied().unwrap_or(false))
            .collect();
        let any = active.iter().any(|&x| x);
        let mut bridge = Mat::zeros(np, r);
        for (p, pad) in self.pads.iter().enumerate() {
            if active[p] {
                bridge.data[p * r..(p + 1) * r].copy_from_slice(self.gm.row(pad.group));
            }
        }
        let bt = bridge.transpose();
        let mut out = Dampers {
            active: active.clone(),
            any,
            ..Dampers::default()
        };
        if any {
            for dir in 0..2 {
                let order: Vec<usize> = if dir == 0 {
                    (0..np).filter(|&p| active[p]).collect()
                } else {
                    (0..np).rev().filter(|&p| active[p]).collect()
                };
                let alpha: Vec<f64> = self.pads.iter().map(|p| p.alpha[dir]).collect();
                // forward substitution in pass order: X_p = B_p + sum_{q before p} gram_pq alpha_q X_q, and the
                // same for Y with right-hand side T_p (gram_pq for q before p)
                let mut x = Mat::zeros(np, r);
                let mut y = Mat::zeros(np, np);
                for (k, &p) in order.iter().enumerate() {
                    let mut xp = bridge.row(p).to_vec();
                    let mut yp = vec![0.0; np];
                    for &q in &order[..k] {
                        let t = self.gram.data[p * np + q];
                        yp[q] += t;
                        let s = t * alpha[q];
                        if s == 0.0 {
                            continue;
                        }
                        for (o, v) in xp.iter_mut().zip(x.row(q)) {
                            *o += s * v;
                        }
                        for (o, v) in yp.iter_mut().zip(y.row(q)) {
                            *o += s * v;
                        }
                    }
                    x.data[p * r..(p + 1) * r].copy_from_slice(&xp);
                    y.data[p * np..(p + 1) * np].copy_from_slice(&yp);
                }
                let bta = bt.mul(&Mat::identity(np).scale_rows(&alpha));
                out.v[dir] = Mat::identity(r).add(&bta.mul(&x), 1.0);
                out.a[dir] = bt.add(&bta.mul(&y), 1.0);
                out.p[dir] = x;
                out.q[dir] = y;
            }
            let gamma_active: Vec<f64> = self
                .pads
                .iter()
                .enumerate()
                .map(|(i, p)| if active[i] { p.half.gamma } else { 0.0 })
                .collect();
            let gp0 = out.p[0].scale_rows(&gamma_active);
            let gq0 = out.q[0].scale_rows(&gamma_active);
            out.p1_hat = out.p[1].mul(&out.v[0]).add(&out.q[1].mul_upper_left(&gp0), 1.0);
            out.q10_hat = out.p[1].mul(&out.a[0]).add(&out.q[1].mul_upper_left(&gq0), 1.0);
            out.v_hat = out.v[1].mul(&out.v[0]).add(&out.a[1].mul(&gp0), 1.0);
            out.a0_hat = out.v[1].mul(&out.a[0]).add(&out.a[1].mul(&gq0), 1.0);
        }
        self.dampers = out;
        Ok(())
    }

    pub fn np(&self) -> usize {
        self.pads.len()
    }
}
