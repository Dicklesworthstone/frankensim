//! Explicit transient SGS admission and output for the cooling scene reader.

use fs_lbm::conjugate::FvSgsConfig;
use fs_lbm::sgs3::{SgsModel, SgsUse};

use super::{
    FvFlow, J, Result, Scene, Transient, Turbulence, VoxelDomain, bad, num, number, quote,
};
use std::fmt::Write as _;

pub(super) const HELP: &str = "\nExploratory transient SGS: solver.sgs requires model (\"smagorinsky\",\n\"wale\" or \"vreman\"), coefficient, filter_width_factor,\nmaximum_eddy_to_molecular and usage: \"exploration\". It requires\ntransient.flow: \"unsteady\" and marched energy. Smagorinsky/WALE use\nfactor * cell_volume^(1/3); Vreman uses factor * EACH directional cell\nwidth and its coefficient is linear (not squared). The ratio cap refuses\nrather than clips. Do not combine with solver.turbulence: \"lvel\" or\nsteady-on-mean-flow energy. Temperature-dependent fluids and solids retain\ntheir original source laws: local molecular mu(T) and the resolved eddy\nviscosity drive momentum separately. The same eddy viscosity drives heat.\nFor either LVEL or SGS, positive solver.turbulent_prandtl sets\nk_t = rho0 Cp nu_t / Pr_t (default 0.9). Source fluid_enthalpy uses the\nlocal endpoint Cp from its original h(T); otherwise Cp is the reference\nvalue. Eddy transport never changes material claims or solid conductivity.\nPr_t changes heat diffusion independently of the momentum coefficient;\nchoose it for the modeled flow, not as a molecular material property.\nResults report its actual value, the model, filter range and final\neddy-viscosity/conductivity diagnostics; no turbulent DNS or\nacceptance-render qualification is implied. Example:\n  frankensim --json cooling-cht examples/cooling-cht/sgs-heated-obstacle.json\n";

pub(super) fn parse(
    value: Option<&J>,
    turbulence: Turbulence,
    transient: Option<&Transient>,
) -> Result<Option<FvSgsConfig>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let object = value
        .as_object()
        .ok_or_else(|| bad("solver.sgs must be an object"))?;
    for (key, _) in object {
        if ![
            "model",
            "coefficient",
            "filter_width_factor",
            "maximum_eddy_to_molecular",
            "usage",
        ]
        .contains(&key.as_str())
        {
            return Err(bad(format!("unsupported solver.sgs field {key:?}")));
        }
    }
    let coefficient = number(value, "coefficient", "solver.sgs")?;
    let model = match value.str_field("model") {
        Some("smagorinsky") => SgsModel::Smagorinsky { cs: coefficient },
        Some("wale") => SgsModel::Wale { cw: coefficient },
        Some("vreman") => SgsModel::Vreman { cv: coefficient },
        _ => {
            return Err(bad(
                "solver.sgs.model must be \"smagorinsky\", \"wale\" or \"vreman\"",
            ));
        }
    };
    let usage = match value.str_field("usage") {
        Some("exploration") => SgsUse::Exploration,
        Some("acceptance-render") => SgsUse::AcceptanceRender,
        _ => {
            return Err(bad(
                "solver.sgs.usage must explicitly declare \"exploration\"",
            ));
        }
    };
    let config = FvSgsConfig {
        model,
        filter_width_factor: number(value, "filter_width_factor", "solver.sgs")?,
        maximum_eddy_to_molecular: number(value, "maximum_eddy_to_molecular", "solver.sgs")?,
        usage,
    };
    config
        .validate()
        .map_err(|e| bad(format!("solver.sgs: {e}")))?;
    if turbulence != Turbulence::Laminar {
        return Err(bad(
            "solver.sgs cannot be combined with solver.turbulence: lvel",
        ));
    }
    let options = transient.and_then(|t| t.unsteady.as_ref()).ok_or_else(|| {
        bad("solver.sgs requires transient.flow: \"unsteady\"; steady and frozen-flow paths do not advance SGS")
    })?;
    if options.mean_flow_energy {
        return Err(bad(
            "solver.sgs requires transient.energy: \"march\"; steady-on-mean-flow omits the resolved velocity-temperature correlation",
        ));
    }
    Ok(Some(config))
}

fn model(config: FvSgsConfig) -> (&'static str, f64) {
    match config.model {
        SgsModel::Smagorinsky { cs } => ("smagorinsky", cs),
        SgsModel::Wale { cw } => ("wale", cw),
        SgsModel::Vreman { cv } => ("vreman", cv),
    }
}

/// Observations of the retained source states used by the native material run.
pub(super) struct MaterialFields {
    pub ratios: Vec<f64>,
    pub conductivity: Vec<f64>,
    pub source_caloric: bool,
}

/// Final projected-field diagnostics, not time averages or resolved spectra.
pub(super) struct Summary {
    config: FvSgsConfig,
    min_filter_m: f64,
    max_filter_m: f64,
    min_filter_by_axis_m: [f64; 3],
    max_filter_by_axis_m: [f64; 3],
    max_eddy: f64,
    max_ratio: f64,
    mean_ratio: f64,
    max_conductivity: f64,
    turbulent_prandtl: f64,
    material_heat: Option<bool>,
}

impl Summary {
    pub(super) fn new(
        scene: &Scene,
        domain: &VoxelDomain,
        flow: &FvFlow,
        material: Option<&MaterialFields>,
    ) -> Option<Self> {
        let config = scene.sgs?;
        let (mut volume, mut weighted_eddy, mut max_eddy, mut max_heat_eddy) =
            (0.0, 0.0, 0.0_f64, 0.0_f64);
        let (mut min_filter_m, mut max_filter_m) = (f64::INFINITY, 0.0_f64);
        let mut min_filter_by_axis_m = [f64::INFINITY; 3];
        let mut max_filter_by_axis_m = [0.0_f64; 3];
        let (mut max_ratio, mut weighted_ratio, mut max_conductivity) = (0.0_f64, 0.0, 0.0_f64);
        for c in 0..domain.cell_count() {
            if !domain.is_fluid(c) {
                continue;
            }
            let cell_volume = domain.volume(c);
            volume += cell_volume;
            weighted_eddy += cell_volume * flow.eddy_viscosity_m2_s[c];
            max_eddy = max_eddy.max(flow.eddy_viscosity_m2_s[c]);
            max_heat_eddy = max_heat_eddy.max(flow.heat_eddy_viscosity_m2_s[c]);
            if let Some(fields) = material {
                max_ratio = max_ratio.max(fields.ratios[c]);
                weighted_ratio += cell_volume * fields.ratios[c];
                max_conductivity = max_conductivity.max(fields.conductivity[c]);
            }
            if matches!(config.model, SgsModel::Vreman { .. }) {
                for (axis, width) in domain.widths(c).into_iter().enumerate() {
                    let width = config.filter_width_factor * width;
                    min_filter_by_axis_m[axis] = min_filter_by_axis_m[axis].min(width);
                    max_filter_by_axis_m[axis] = max_filter_by_axis_m[axis].max(width);
                    min_filter_m = min_filter_m.min(width);
                    max_filter_m = max_filter_m.max(width);
                }
            } else {
                let width = config.filter_width_factor * fs_math::det::pow(cell_volume, 1.0 / 3.0);
                min_filter_m = min_filter_m.min(width);
                max_filter_m = max_filter_m.max(width);
            }
        }
        let nu = scene.fluid.kinematic_viscosity_m2_s;
        Some(Self {
            config,
            min_filter_m,
            max_filter_m,
            min_filter_by_axis_m,
            max_filter_by_axis_m,
            max_eddy,
            max_ratio: material.map_or(max_eddy / nu, |_| max_ratio),
            mean_ratio: material.map_or(weighted_eddy / volume / nu, |_| weighted_ratio / volume),
            max_conductivity: material.map_or_else(
                || scene.fluid.volumetric_heat_capacity() * max_heat_eddy / flow.turbulent_prandtl,
                |_| max_conductivity,
            ),
            turbulent_prandtl: flow.turbulent_prandtl,
            material_heat: material.map(|fields| fields.source_caloric),
        })
    }

    /// Append members inside the existing flow object. Existing models retain
    /// their original JSON; Vreman additionally reports the actual axis widths.
    pub(super) fn json(&self, out: &mut String) -> Result<()> {
        let (name, coefficient) = model(self.config);
        let _ = write!(
            out,
            ",\"turbulence\":{},\"max_eddy_viscosity_ratio\":{},\"sgs\":{{\"model\":{},\"coefficient\":{},\"filter_width_factor\":{},\"maximum_eddy_to_molecular\":{},\"usage\":\"exploration\",\"thermal_prandtl\":{},\"min_filter_width_m\":{},\"max_filter_width_m\":{},\"final_max_eddy_viscosity_m2_s\":{},\"final_volume_mean_eddy_viscosity_ratio\":{},\"final_max_turbulent_conductivity_w_m_k\":{}",
            quote(name),
            num(self.max_ratio)?,
            quote(name),
            num(coefficient)?,
            num(self.config.filter_width_factor)?,
            num(self.config.maximum_eddy_to_molecular)?,
            num(self.turbulent_prandtl)?,
            num(self.min_filter_m)?,
            num(self.max_filter_m)?,
            num(self.max_eddy)?,
            num(self.mean_ratio)?,
            num(self.max_conductivity)?
        );
        if matches!(self.config.model, SgsModel::Vreman { .. }) {
            let lo = self.min_filter_by_axis_m;
            let hi = self.max_filter_by_axis_m;
            let _ = write!(
                out,
                ",\"filter_width_definition\":\"directional-cell-widths\",\"min_filter_width_by_axis_m\":[{},{},{}],\"max_filter_width_by_axis_m\":[{},{},{}]",
                num(lo[0])?,
                num(lo[1])?,
                num(lo[2])?,
                num(hi[0])?,
                num(hi[1])?,
                num(hi[2])?
            );
        }
        if let Some(source_caloric) = self.material_heat {
            let _ = write!(
                out,
                ",\"viscosity_ratio_basis\":\"applied-local-molecular-viscosity\",\"thermal_capacity_basis\":{}",
                quote(if source_caloric {
                    "endpoint-source-cp"
                } else {
                    "reference-cp"
                })
            );
        }
        out.push('}');
        Ok(())
    }

    pub(super) fn text(&self, out: &mut String) {
        let (name, coefficient) = model(self.config);
        let _ = writeln!(
            out,
            "turbulence={name}\nsgs_usage=exploration\nsgs_coefficient={coefficient}\nsgs_filter_width_factor={}\nsgs_maximum_eddy_to_molecular={}\nsgs_min_filter_width_m={}\nsgs_max_filter_width_m={}\nsgs_thermal_prandtl={}\nfinal_max_eddy_viscosity_m2_s={}\nmax_eddy_viscosity_ratio={}\nfinal_volume_mean_eddy_viscosity_ratio={}\nfinal_max_turbulent_conductivity_w_m_k={}",
            self.config.filter_width_factor,
            self.config.maximum_eddy_to_molecular,
            self.min_filter_m,
            self.max_filter_m,
            self.turbulent_prandtl,
            self.max_eddy,
            self.max_ratio,
            self.mean_ratio,
            self.max_conductivity
        );
        if matches!(self.config.model, SgsModel::Vreman { .. }) {
            let _ = writeln!(
                out,
                "sgs_filter_width_definition=directional-cell-widths\nsgs_min_filter_width_by_axis_m={:?}\nsgs_max_filter_width_by_axis_m={:?}",
                self.min_filter_by_axis_m, self.max_filter_by_axis_m
            );
        }
        if let Some(source_caloric) = self.material_heat {
            let _ = writeln!(
                out,
                "sgs_viscosity_ratio_basis=applied-local-molecular-viscosity\nsgs_thermal_capacity_basis={}",
                if source_caloric {
                    "endpoint-source-cp"
                } else {
                    "reference-cp"
                }
            );
        }
    }
}
