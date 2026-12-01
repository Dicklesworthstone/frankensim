//! Entropy-stable, isentropic quasi-1-D Euler on the existing duct mesh.
//!
//! The state is the density perturbation and axial momentum, normalized by
//! the reference density and sound speed. Both acoustic characteristics are
//! evolved. The same face flux serves LGL flux differencing and the element's
//! optional subcell finite-volume blend. A discrete gradient enforces the
//! temporal entropy chain rule with one common stage on both sides of a face.

use super::{DgDuct, DgMedium, GasState, LglRule};
use fs_math::det;

pub(super) mod radiation;
#[cfg(test)]
mod tests;
mod wall;

const ITERATIONS: usize = 64;
const ENTROPY_TOLERANCE: f64 = 1e-14;

/// Isentropic boundary condition for one held time step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IsentropicBoundary {
    /// Reflect the axial velocity at a rigid end.
    Closed,
    /// Set the incoming characteristic to its equilibrium value.
    Matched,
    /// Incoming simple-wave pressure above equilibrium [Pa].
    IncomingPressurePa(f64),
    /// Right-end radiation through the bound circular baffled piston.
    BaffledPiston,
}

/// Elementwise blend of DG and dissipative finite-volume subcells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsentropicShockCapture {
    /// Minimum RMS pressure-equivalent signal [Pa] for a relative mode ratio.
    /// The pressure and volume-velocity scales are those of the reference gas.
    pub minimum_signal_pa: f64,
    /// Squared highest-mode fraction at which the blend starts.
    pub start: f64,
    /// Squared fraction at which the maximum blend is used.
    pub full: f64,
    /// Maximum fraction of the subcell residual in an element.
    pub maximum_blend: f64,
    /// Maximum fraction of elements allowed at the maximum blend.
    pub maximum_saturated_fraction: f64,
}

impl IsentropicShockCapture {
    pub(super) fn is_valid(self) -> bool {
        self.minimum_signal_pa.is_finite()
            && self.minimum_signal_pa >= 0.0
            && self.start >= 0.0
            && self.full > self.start
            && self.full <= 1.0
            && self.maximum_blend > 0.0
            && self.maximum_blend <= 1.0
            && (0.0..=1.0).contains(&self.maximum_saturated_fraction)
    }
}

pub(super) struct ModalProjection {
    highest: Vec<f64>,
    mode_norm: f64,
}

impl ModalProjection {
    pub(super) fn new(rule: &LglRule) -> Self {
        let highest: Vec<_> = rule
            .nodes
            .iter()
            .map(|&xi| super::legendre_p_and_derivs(rule.order, xi).0)
            .collect();
        let mode_norm = rule
            .weights
            .iter()
            .zip(&highest)
            .map(|(&w, &p)| w * p * p)
            .sum();
        Self { highest, mode_norm }
    }

    pub(super) fn level(
        &self,
        rule: &LglRule,
        capture: IsentropicShockCapture,
        floor: f64,
        signal: impl Iterator<Item = [f64; 2]>,
    ) -> f64 {
        let mut pressure = 0.0;
        let mut flow = 0.0;
        let mut norm = 0.0;
        for ((&w, &p), [a, b]) in rule.weights.iter().zip(&self.highest).zip(signal) {
            pressure += w * p * a;
            flow += w * p * b;
            norm += w * (a * a + b * b);
        }
        let fraction = if norm > floor {
            (pressure * pressure + flow * flow) / (self.mode_norm * norm).max(f64::MIN_POSITIVE)
        } else {
            0.0
        };
        ((fraction - capture.start) / (capture.full - capture.start)).clamp(0.0, 1.0)
    }
}

/// Admission or step failure. A refused step preserves the accepted state.
#[derive(Debug, Clone, PartialEq)]
pub enum IsentropicDgError {
    /// Unsupported geometry, gas, wall model or controls.
    Unsupported(&'static str),
    /// A node left the admitted positive, finite, subsonic domain.
    Node {
        /// Zero-based axial element.
        element: usize,
        /// Local LGL node, or the end node for a boundary state.
        node: usize,
    },
    /// The requested step exceeds the subcell wave-speed bound.
    Clock {
        /// Requested time step [s].
        requested_s: f64,
        /// Maximum admitted time step [s].
        maximum_s: f64,
    },
    /// The nonlinear stage failed its bounded solve.
    Stage {
        /// Largest last correction relative to the largest state coordinate.
        relative_correction: f64,
    },
    /// The local discrete entropy balance did not close.
    Entropy {
        /// First refused axial element.
        element: usize,
        /// Signed relative residual after subtracting supplied entropy.
        residual: f64,
    },
    /// Too many elements require the maximum subcell blend.
    Saturated {
        /// Axial elements at the maximum blend.
        elements: Vec<usize>,
    },
}

impl core::fmt::Display for IsentropicDgError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "isentropic DG: {self:?}")
    }
}

impl std::error::Error for IsentropicDgError {}

/// Energy balance of one accepted isentropic DG step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsentropicDgStep {
    /// Acoustic entropy supplied through external end faces [J].
    pub boundary_energy_j: f64,
    /// Numerical entropy dissipation at element and boundary faces [J].
    pub interface_dissipation_j: f64,
    /// Numerical entropy dissipation from activated subcell faces [J].
    pub subcell_dissipation_j: f64,
    /// Physical dissipation integrated from the admitted wall slip and drag [J].
    pub wall_dissipation_j: f64,
    /// Signed work delivered by the duct to the attached radiation model [J].
    pub outlet_radiation_work_j: f64,
    /// Irreversible loss in the attached radiation model [J].
    pub radiation_dissipation_j: f64,
    /// Largest absolute scaled entropy balance residual over all elements.
    pub maximum_relative_residual: f64,
    /// Largest subcell blend used on this step.
    pub maximum_blend: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct State {
    density: f64,
    momentum: f64,
}

impl State {
    fn dot(self, other: Self) -> f64 {
        self.density * other.density + self.momentum * other.momentum
    }

    fn difference(self, other: Self) -> Self {
        Self {
            density: self.density - other.density,
            momentum: self.momentum - other.momentum,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Primitive {
    state: State,
    log_density: f64,
    velocity: f64,
    pressure: f64,
    enthalpy: f64,
    sound: f64,
}

impl Primitive {
    fn entropy_variables(self) -> State {
        State {
            density: self.enthalpy - 0.5 * self.velocity * self.velocity,
            momentum: self.velocity,
        }
    }
}

#[derive(Clone, Copy)]
struct Gas {
    gamma: f64,
    sound: f64,
    pressure_scale: f64,
}

fn log_near_one(delta: f64) -> f64 {
    let value = 1.0 + delta;
    if value == 1.0 {
        delta
    } else {
        det::ln(value) * (delta / (value - 1.0))
    }
}

fn sinhc_minus_one(x: f64) -> f64 {
    if x.abs() < 0.02 {
        let square = x * x;
        square * (1.0 / 6.0 + square * (1.0 / 120.0 + square / 5040.0))
    } else {
        (det::expm1(x) - det::expm1(-x)) / (2.0 * x) - 1.0
    }
}

impl Gas {
    fn primitive(self, state: State) -> Option<Primitive> {
        if !state.density.is_finite() || state.density <= -1.0 || !state.momentum.is_finite() {
            return None;
        }
        let log_density = log_near_one(state.density);
        let velocity = state.momentum / (1.0 + state.density);
        let exponent = (self.gamma - 1.0) * log_density;
        let sound = det::exp(0.5 * exponent);
        let pressure = det::expm1(self.gamma * log_density) / self.gamma;
        let enthalpy = det::expm1(exponent) / (self.gamma - 1.0);
        (velocity.abs() < sound
            && pressure.is_finite()
            && enthalpy.is_finite()
            && sound.is_finite())
        .then_some(Primitive {
            state,
            log_density,
            velocity,
            pressure,
            enthalpy,
            sound,
        })
    }

    // Exact chain rule for relative internal energy plus m^2/(2 rho).
    // Evaluate the density divided difference symmetrically in log density.
    fn discrete_gradient(self, old: Primitive, new: Primitive) -> State {
        let secant = self.mean_enthalpy(old.log_density, new.log_density);
        State {
            density: secant - 0.5 * old.velocity * new.velocity,
            momentum: 0.5 * (old.velocity + new.velocity),
        }
    }

    fn mean_enthalpy(self, left_log: f64, right_log: f64) -> f64 {
        let half_span = 0.5 * (right_log - left_log);
        let centre = 0.5 * (right_log + left_log) * (self.gamma - 1.0);
        let denominator = sinhc_minus_one(half_span);
        let ratio_minus_one =
            (sinhc_minus_one(self.gamma * half_span) - denominator) / (1.0 + denominator);
        let density_minus_one = det::expm1(centre);
        (1.0 + density_minus_one).mul_add(ratio_minus_one, density_minus_one) / (self.gamma - 1.0)
    }

    fn entropy_stage(self, gradient: State) -> Option<Primitive> {
        let enthalpy = gradient.density + 0.5 * gradient.momentum * gradient.momentum;
        let density = det::expm1(log_near_one((self.gamma - 1.0) * enthalpy) / (self.gamma - 1.0));
        self.primitive(State {
            density,
            momentum: (1.0 + density) * gradient.momentum,
        })
    }

    fn exterior(
        self,
        inner: Primitive,
        condition: IsentropicBoundary,
        left: bool,
    ) -> Option<Primitive> {
        let drive = match condition {
            IsentropicBoundary::Closed => {
                return self.primitive(State {
                    momentum: -inner.state.momentum,
                    ..inner.state
                });
            }
            IsentropicBoundary::Matched => 0.0,
            IsentropicBoundary::BaffledPiston => return None,
            IsentropicBoundary::IncomingPressurePa(pressure) => {
                let ratio_delta = self.gamma * pressure / self.pressure_scale;
                if !ratio_delta.is_finite() || ratio_delta <= -1.0 {
                    return None;
                }
                4.0 * det::expm1(
                    (self.gamma - 1.0) / (2.0 * self.gamma) * log_near_one(ratio_delta),
                ) / (self.gamma - 1.0)
            }
        };
        let offset =
            2.0 * det::expm1(0.5 * (self.gamma - 1.0) * inner.log_density) / (self.gamma - 1.0);
        let (plus, minus) = if left {
            (drive, inner.velocity - offset)
        } else {
            (inner.velocity + offset, -drive)
        };
        let velocity = 0.5 * (plus + minus);
        let log_density =
            2.0 * log_near_one(0.25 * (self.gamma - 1.0) * (plus - minus)) / (self.gamma - 1.0);
        let density = det::expm1(log_density);
        self.primitive(State {
            density,
            momentum: (1.0 + density) * velocity,
        })
    }

    fn flux(self, left: Primitive, right: Primitive) -> State {
        let half_span = 0.5 * (right.log_density - left.log_density);
        // [p]/[h] has the continuous equal-density limit rho. Its use in
        // the mass flux gives [v]·F = [p u] for the entropy pair.
        let mean_log_density = 0.5 * (left.log_density + right.log_density);
        let density = det::exp(mean_log_density) * (1.0 + sinhc_minus_one(self.gamma * half_span))
            / (1.0 + sinhc_minus_one((self.gamma - 1.0) * half_span));
        let velocity = 0.5 * (left.velocity + right.velocity);
        let mass = density * velocity;
        State {
            density: mass,
            momentum: mass * velocity + 0.5 * (left.pressure + right.pressure),
        }
    }

    fn face(self, left: Primitive, right: Primitive, area: f64) -> Face {
        let flux = self.flux(left, right);
        let jump = right.state.difference(left.state);
        let left_v = left.entropy_variables();
        let right_v = right.entropy_variables();
        let diffusion =
            0.5 * area * (left.sound + left.velocity.abs()).max(right.sound + right.velocity.abs());
        let flux = State {
            density: area * flux.density - diffusion * jump.density,
            momentum: area * flux.momentum - diffusion * jump.momentum,
        };
        let entropy = 0.5
            * (left_v.dot(flux) + right_v.dot(flux)
                - area * (left.pressure * left.velocity + right.pressure * right.velocity));
        let velocity_jump = right.velocity - left.velocity;
        let mean_density = 1.0 + 0.5 * (left.state.density + right.state.density);
        let dissipation = diffusion
            * ((right.enthalpy - left.enthalpy) * jump.density
                + mean_density * velocity_jump * velocity_jump);
        Face {
            flux,
            entropy,
            dissipation,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Face {
    flux: State,
    entropy: f64,
    dissipation: f64,
}

#[derive(Clone, Copy, Default)]
struct ElementBalance {
    boundary: f64,
    interface: f64,
    subcell: f64,
}

/// Isentropic Euler DG with optional viscothermal history and reusable step workspace.
pub struct IsentropicDg {
    gas: Gas,
    rule: LglRule,
    position: Vec<f64>,
    area: Vec<f64>,
    volume: Vec<f64>,
    modal_projection: ModalProjection,
    capture: Option<IsentropicShockCapture>,
    state: Vec<State>,
    trial: Vec<State>,
    old: Vec<Primitive>,
    stage: Vec<Primitive>,
    gradient: Vec<State>,
    rhs: Vec<State>,
    faces: Vec<Face>,
    balance: Vec<ElementBalance>,
    wall: Option<wall::Wall>,
    radiation: Option<radiation::Outlet>,
    blend: Vec<f64>,
    saturated: Vec<usize>,
    minimum_subcell_length: f64,
}

impl DgDuct<GasState> {
    /// Start a quiescent nonlinear state on the same admitted axial mesh.
    ///
    /// Retains an admitted uniform or spatial circular wall realization.
    /// Discontinuous junctions and coupled linear ports require their own
    /// nonlinear exchange laws.
    pub fn nonlinear_isentropic(
        &self,
        capture: Option<IsentropicShockCapture>,
    ) -> Result<IsentropicDg, IsentropicDgError> {
        if self.gas_field.is_some()
            || (self.memory_dofs != 0 && self.viscothermal.is_none())
            || self.compliant_wall.is_some()
            || self.molecular.is_some()
            || self.gas.porous_diffusive_model().is_some()
            || !self.side_ports.is_empty()
            || matches!(
                self.inlet,
                super::DgBoundary::Resistive(_) | super::DgBoundary::Port(_)
            )
            || matches!(
                self.outlet,
                super::DgBoundary::Resistive(_) | super::DgBoundary::Port(_)
            )
        {
            return Err(IsentropicDgError::Unsupported(
                "uniform gas, rigid walls and circular wall diffusion required",
            ));
        }
        IsentropicDg::new(self, capture)
    }
}

impl IsentropicDg {
    fn new(
        duct: &DgDuct<GasState>,
        capture: Option<IsentropicShockCapture>,
    ) -> Result<Self, IsentropicDgError> {
        if let Some(capture) = capture
            && !capture.is_valid()
        {
            return Err(IsentropicDgError::Unsupported(
                "invalid shock-capturing controls",
            ));
        }
        let n = duct.lgl.nodes.len();
        let elements = duct.elements.len();
        let nodes = elements * n;
        let mut position = Vec::with_capacity(nodes);
        let mut area: Vec<f64> = Vec::with_capacity(nodes);
        let mut volume = Vec::with_capacity(nodes);
        let gamma = duct.gas.gamma;
        let sound = duct.gas.sound_speed;
        let pressure_scale = duct.gas.density * sound * sound;
        if !(gamma > 1.0 && sound > 0.0 && pressure_scale > 0.0 && pressure_scale.is_finite()) {
            return Err(IsentropicDgError::Unsupported(
                "invalid ideal-gas reference state",
            ));
        }
        let mut minimum_subcell_length = f64::INFINITY;
        for element in &duct.elements {
            if let Some(previous) = area.last().copied() {
                let current = element.areas[0];
                if (current - previous).abs() > 64.0 * f64::EPSILON * current.max(previous) {
                    return Err(IsentropicDgError::Unsupported(
                        "discontinuous area requires a junction law",
                    ));
                }
            }
            position.extend_from_slice(&element.nodes_x);
            area.extend_from_slice(&element.areas);
            for (&weight, &cross_section) in duct.lgl.weights.iter().zip(&element.areas) {
                let length = 0.5 * element.length * weight;
                minimum_subcell_length = minimum_subcell_length.min(length);
                volume.push(length * cross_section);
            }
        }
        let wall = wall::Wall::from_duct(duct, &volume, pressure_scale)?;
        Ok(Self {
            gas: Gas {
                gamma,
                sound,
                pressure_scale,
            },
            rule: duct.lgl.clone(),
            position,
            area,
            volume,
            modal_projection: ModalProjection::new(&duct.lgl),
            capture,
            state: vec![State::default(); nodes],
            trial: vec![State::default(); nodes],
            old: vec![Primitive::default(); nodes],
            stage: vec![Primitive::default(); nodes],
            gradient: vec![State::default(); nodes],
            rhs: vec![State::default(); nodes],
            faces: vec![Face::default(); elements + 1],
            balance: vec![ElementBalance::default(); elements],
            wall,
            radiation: None,
            blend: vec![0.0; elements],
            saturated: Vec::with_capacity(elements),
            minimum_subcell_length,
        })
    }

    /// Axial positions [m] in element-major LGL order.
    #[must_use]
    pub fn positions_m(&self) -> &[f64] {
        &self.position
    }

    /// Number of retained physical wall-memory coordinates.
    #[must_use]
    pub fn wall_memory_dofs(&self) -> usize {
        self.wall.as_ref().map_or(0, wall::Wall::memory_dofs)
    }

    /// Current physical energy in the retained wall-memory coordinates [J].
    #[must_use]
    pub fn wall_stored_energy_j(&self) -> f64 {
        self.gas.pressure_scale * self.wall.as_ref().map_or(0.0, wall::Wall::stored)
    }

    /// Bind a quiescent circular piston at the right endpoint's actual area.
    ///
    /// Subsequent steps require this fixed clock and a right
    /// [`IsentropicBoundary::BaffledPiston`] condition. The exterior uses the
    /// interior reference gas in an infinite rigid baffle.
    pub fn bind_baffled_piston_outlet(&mut self, step_s: f64) -> Result<(), IsentropicDgError> {
        if self.radiation.is_some() {
            return Err(IsentropicDgError::Unsupported(
                "radiation outlet already bound",
            ));
        }
        let area = self.area[self.area.len() - 1];
        self.radiation = Some(radiation::Outlet::new(self.gas, area, step_s)?);
        Ok(())
    }

    /// Current storage in the accepted radiation history [J].
    #[must_use]
    pub fn radiation_stored_energy_j(&self) -> f64 {
        self.radiation
            .as_ref()
            .map_or(0.0, radiation::Outlet::stored)
    }

    /// Total relative mechanical entropy plus wall and radiation storage [J].
    #[must_use]
    pub fn stored_energy_j(&self) -> f64 {
        let fluid: f64 = self
            .state
            .iter()
            .zip(&self.volume)
            .map(|(state, volume)| {
                let internal =
                    state.density * self.gas.mean_enthalpy(0.0, log_near_one(state.density));
                let kinetic = 0.5 * state.momentum * state.momentum / (1.0 + state.density);
                volume * (internal + kinetic)
            })
            .sum();
        self.gas.pressure_scale * fluid
            + self.wall_stored_energy_j()
            + self.radiation_stored_energy_j()
    }

    /// Gauge pressure [Pa] and axial particle velocity [m/s] at an accepted node.
    #[must_use]
    pub fn sample(&self, node: usize) -> Option<(f64, f64)> {
        let state = self.gas.primitive(*self.state.get(node)?)?;
        Some((
            self.gas.pressure_scale * state.pressure,
            self.gas.sound * state.velocity,
        ))
    }

    fn node_error(&self, index: usize) -> IsentropicDgError {
        let n = self.rule.nodes.len();
        IsentropicDgError::Node {
            element: index / n,
            node: index % n,
        }
    }

    fn prepare_blend(&mut self) -> Result<(), IsentropicDgError> {
        let Some(capture) = self.capture else {
            return Ok(());
        };
        self.saturated.clear();
        let n = self.rule.nodes.len();
        let floor = 2.0 * (capture.minimum_signal_pa / self.gas.pressure_scale).powi(2);
        for (element, nodes) in self.state.chunks_exact(n).enumerate() {
            let signal = nodes.iter().map(|state| [state.density, state.momentum]);
            let level = self
                .modal_projection
                .level(&self.rule, capture, floor, signal);
            self.blend[element] = capture.maximum_blend * level;
            if level == 1.0 {
                self.saturated.push(element);
            }
        }
        if self.saturated.len() as f64 / self.blend.len() as f64
            > capture.maximum_saturated_fraction
        {
            return Err(IsentropicDgError::Saturated {
                elements: self.saturated.clone(),
            });
        }
        Ok(())
    }

    fn residual(&mut self, boundary: [IsentropicBoundary; 2]) -> Result<f64, IsentropicDgError> {
        let n = self.rule.nodes.len();
        let count = self.state.len();
        let elements = count / n;
        let first = self.stage[0];
        let last = self.stage[count - 1];
        let left = self
            .gas
            .exterior(first, boundary[0], true)
            .ok_or_else(|| self.node_error(0))?;
        self.faces[0] = self.gas.face(left, first, self.area[0]);
        let area = self.area[count - 1];
        let right = if let Some(outlet) = &mut self.radiation {
            let (trace, face) = outlet.face(self.gas, last, area)?;
            self.faces[elements] = face;
            trace
        } else {
            let right = self
                .gas
                .exterior(last, boundary[1], false)
                .ok_or_else(|| self.node_error(count - 1))?;
            self.faces[elements] = self.gas.face(last, right, area);
            right
        };
        for (index, condition) in [(0, boundary[0]), (elements, boundary[1])] {
            if condition == IsentropicBoundary::Closed {
                // The mirror pair has zero mass and entropy flux by symmetry.
                self.faces[index].flux.density = 0.0;
                self.faces[index].entropy = 0.0;
            }
        }
        for element in 1..elements {
            let i = element * n;
            self.faces[element] = self
                .gas
                .face(self.stage[i - 1], self.stage[i], self.area[i - 1]);
        }
        let maximum_speed = self
            .stage
            .iter()
            .chain([&left, &right])
            .map(|node| node.sound + node.velocity.abs())
            .fold(0.0, f64::max);
        for e in 0..elements {
            let offset = e * n;
            let a = &self.area[offset..offset + n];
            let state = &self.stage[offset..offset + n];
            let rhs = &mut self.rhs[offset..offset + n];
            let left_face = self.faces[e];
            let right_face = self.faces[e + 1];
            let blend = self.blend[e];
            let balance = &mut self.balance[e];
            *balance = ElementBalance {
                boundary: left_face.entropy - right_face.entropy,
                interface: 0.5 * (left_face.dissipation + right_face.dissipation),
                subcell: 0.0,
            };
            // Flux differencing with the paired p dA source. The difference
            // p_j - p_i makes a resting tapered duct exactly stationary.
            for i in 0..n {
                let mut volume_flux = State::default();
                for j in 0..n {
                    let f = self.gas.flux(state[i], state[j]);
                    let weight =
                        self.rule.weights[i] * self.rule.diff_matrix[i * n + j] * (a[i] + a[j]);
                    volume_flux.density -= weight * f.density;
                    volume_flux.momentum -= weight
                        * (f.density * 0.5 * (state[i].velocity + state[j].velocity)
                            + 0.5 * (state[j].pressure - state[i].pressure));
                }
                rhs[i] = State {
                    density: (1.0 - blend) * volume_flux.density,
                    momentum: (1.0 - blend) * volume_flux.momentum,
                };
            }
            if blend > 0.0 {
                // Elementwise constant blend preserves the shared edge flux.
                // Subcell interfaces use the same pressure-area correction.
                for i in 0..n - 1 {
                    let j = i + 1;
                    let area = 0.5 * (a[i] + a[j]);
                    let f = self.gas.face(state[i], state[j], area);
                    rhs[i].density -= blend * f.flux.density;
                    rhs[j].density += blend * f.flux.density;
                    rhs[i].momentum -= blend * (f.flux.momentum - area * state[i].pressure);
                    rhs[j].momentum += blend * (f.flux.momentum - area * state[j].pressure);
                    balance.subcell += blend * f.dissipation;
                }
            }
            for (i, sign, face) in [(0, 1.0, left_face), (n - 1, -1.0, right_face)] {
                let node = state[i];
                let mass = (1.0 - blend) * a[i] * node.state.momentum;
                rhs[i].density += sign * (face.flux.density - mass);
                rhs[i].momentum +=
                    sign * (face.flux.momentum - a[i] * node.pressure - mass * node.velocity);
            }
            for (i, r) in rhs.iter_mut().enumerate() {
                r.density /= self.volume[offset + i];
                r.momentum /= self.volume[offset + i];
            }
        }
        Ok(0.4 * self.minimum_subcell_length / (self.gas.sound * maximum_speed))
    }

    /// Advance by a held physical step [s]. Supplied conditions are ordered inlet, outlet.
    ///
    /// The temporal discrete gradient uses an implicit bounded fixed-point
    /// solve, with a local entropy check before publication. Step refusal
    /// preserves the accepted nodal state and all physical histories.
    pub fn step(
        &mut self,
        dt_s: f64,
        boundary: [IsentropicBoundary; 2],
    ) -> Result<IsentropicDgStep, IsentropicDgError> {
        if !(dt_s > 0.0 && dt_s.is_finite()) {
            return Err(IsentropicDgError::Unsupported(
                "positive finite time step required",
            ));
        }
        if boundary[0] == IsentropicBoundary::BaffledPiston
            || (boundary[1] == IsentropicBoundary::BaffledPiston) != self.radiation.is_some()
        {
            return Err(IsentropicDgError::Unsupported(
                "baffled piston requires a bound right outlet",
            ));
        }
        if let Some(outlet) = &mut self.radiation {
            outlet.prepare(dt_s)?;
        }
        self.prepare_blend()?;
        self.trial.copy_from_slice(&self.state);
        for (i, &state) in self.state.iter().enumerate() {
            self.old[i] = self
                .gas
                .primitive(state)
                .ok_or_else(|| self.node_error(i))?;
        }
        let clock = dt_s * self.gas.sound;
        if let Some(wall) = &mut self.wall {
            wall.prepare(dt_s);
        }
        let mut entropy_error = None;
        let mut relative_correction = f64::INFINITY;
        for _ in 0..ITERATIONS {
            for i in 0..self.state.len() {
                let new = self
                    .gas
                    .primitive(self.trial[i])
                    .ok_or_else(|| self.node_error(i))?;
                let gradient = self.gas.discrete_gradient(self.old[i], new);
                self.gradient[i] = gradient;
                self.stage[i] = self
                    .gas
                    .entropy_stage(gradient)
                    .ok_or_else(|| self.node_error(i))?;
            }
            let maximum_s = self.residual(boundary)?;
            if dt_s > maximum_s {
                return Err(IsentropicDgError::Clock {
                    requested_s: dt_s,
                    maximum_s,
                });
            }
            if let Some(wall) = &mut self.wall {
                wall.evaluate(&self.gradient, &self.volume);
            }
            let mut largest_difference: f64 = 0.0;
            let mut largest_state: f64 = 0.0;
            for i in 0..self.state.len() {
                let mut next = State {
                    density: clock.mul_add(self.rhs[i].density, self.state[i].density),
                    momentum: clock.mul_add(self.rhs[i].momentum, self.state[i].momentum),
                };
                if let Some(wall) = &self.wall {
                    next.density += wall.increment[i].density;
                    next.momentum += wall.increment[i].momentum;
                }
                let delta = next.difference(self.trial[i]);
                largest_difference = largest_difference
                    .max(delta.density.abs())
                    .max(delta.momentum.abs());
                largest_state = largest_state
                    .max(next.density.abs())
                    .max(next.momentum.abs());
                self.rhs[i] = next;
            }
            relative_correction = largest_difference / largest_state.max(f64::MIN_POSITIVE);
            if relative_correction <= 16.0 * f64::EPSILON {
                if let Some(wall) = &mut self.wall {
                    wall.prepare_balance(&self.gradient);
                }
                match self.accept(clock, largest_state) {
                    Ok(report) => {
                        core::mem::swap(&mut self.trial, &mut self.state);
                        if let Some(wall) = &mut self.wall {
                            wall.commit();
                        }
                        if let Some(outlet) = &mut self.radiation {
                            outlet.commit();
                        }
                        return Ok(report);
                    }
                    Err(error) => entropy_error = Some(error),
                }
            }
            self.trial.copy_from_slice(&self.rhs);
        }
        Err(entropy_error.unwrap_or(IsentropicDgError::Stage {
            relative_correction,
        }))
    }

    fn accept(
        &self,
        clock: f64,
        largest_state: f64,
    ) -> Result<IsentropicDgStep, IsentropicDgError> {
        let n = self.rule.nodes.len();
        // In a quiescent element the local acoustic energy can underflow
        // long before the global fixed-point correction does. The local
        // balance uses an absolute roundoff scale only below that signal.
        let roundoff_energy_density = f64::EPSILON * largest_state * largest_state;
        let mut result = IsentropicDgStep {
            boundary_energy_j: 0.0,
            interface_dissipation_j: 0.0,
            subcell_dissipation_j: 0.0,
            wall_dissipation_j: 0.0,
            outlet_radiation_work_j: 0.0,
            radiation_dissipation_j: 0.0,
            maximum_relative_residual: 0.0,
            maximum_blend: 0.0,
        };
        for (element, balance) in self.balance.iter().enumerate() {
            let wall = self
                .wall
                .as_ref()
                .map_or(wall::Balance::default(), |wall| wall.balance[element]);
            let mut change = wall.stored_change;
            let mut scale = clock * (balance.boundary.abs() + balance.interface + balance.subcell)
                + wall.stored_scale
                + wall.loss;
            for i in element * n..(element + 1) * n {
                change +=
                    self.volume[i] * self.gradient[i].dot(self.trial[i].difference(self.state[i]));
                scale += self.volume[i]
                    * (self.state[i].dot(self.state[i])
                        + self.trial[i].dot(self.trial[i])
                        + roundoff_energy_density);
            }
            let supplied =
                clock * (balance.boundary - balance.interface - balance.subcell) - wall.loss;
            let residual = (change - supplied) / scale.max(f64::MIN_POSITIVE);
            if !residual.is_finite() || residual.abs() > ENTROPY_TOLERANCE {
                return Err(IsentropicDgError::Entropy { element, residual });
            }
            result.interface_dissipation_j += balance.interface;
            result.subcell_dissipation_j += balance.subcell;
            result.wall_dissipation_j += wall.loss;
            result.maximum_relative_residual = result.maximum_relative_residual.max(residual.abs());
            result.maximum_blend = result.maximum_blend.max(self.blend[element]);
        }
        let scale_j = clock * self.gas.pressure_scale;
        let right = self.faces[self.balance.len()].entropy;
        if let Some(outlet) = &self.radiation {
            result.boundary_energy_j = self.faces[0].entropy * scale_j;
            result.outlet_radiation_work_j = right * scale_j;
            result.radiation_dissipation_j = outlet.dissipation();
        } else {
            result.boundary_energy_j = (self.faces[0].entropy - right) * scale_j;
        }
        result.interface_dissipation_j *= scale_j;
        result.subcell_dissipation_j *= scale_j;
        result.wall_dissipation_j *= self.gas.pressure_scale;
        Ok(result)
    }
}
