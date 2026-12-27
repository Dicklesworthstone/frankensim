//! What a solved scene shows about its own model.
//!
//! A steady laminar solve converges whether or not a real flow would be
//! steady, and a scene without an `emissivity` solves without radiation. Both
//! answers look finished. These checks read the solved fields and say when
//! something the model leaves out is large enough to change the answer.

use fs_exec::CancelGate;
use fs_lbm::conjugate::{
    EnergySolution, RadiationConfig, SurfaceExchange, Turbulence, VoxelDomain,
};

use super::{COMPACT_MATERIAL, FaceRule, Result, Scene, solver_failure};

/// Wakes behind blunt bodies start to shed vortices at Reynolds numbers of
/// about 50 (a cylinder) to 150 (a blunt plate) on their thickness. Above the
/// larger one a steady wake is the exception.
const SHEDDING_REYNOLDS: f64 = 150.0;

/// Radiation is worth a warning from this share of the heat the air takes.
const RADIATION_SHARE: f64 = 0.1;

/// Rays traced at most when judging radiation the scene leaves out.
const JUDGING_RAYS: usize = 2_000_000;

/// One effect the model leaves out and the answer says is large.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Finding {
    /// Short name of the missing effect.
    pub about: &'static str,
    /// What was found, and what to do about it.
    pub message: String,
}

/// Check a steady solve of `scene`.
pub(super) fn of_steady_solve(
    scene: &Scene,
    domain: &VoxelDomain,
    velocity_m_s: &[[f64; 3]],
    flow_is_time_resolved: bool,
    energy: &EnergySolution,
    gate: &CancelGate,
) -> Result<Vec<Finding>> {
    let mirrors = scene.faces.map(|rule| matches!(rule, FaceRule::Symmetry));
    let mut found = Vec::new();
    if scene.turbulence == Turbulence::Laminar && !flow_is_time_resolved {
        let viscosity = scene.fluid.kinematic_viscosity_m2_s;
        if let Some(wake) = fastest_steady_wake(domain, velocity_m_s, viscosity, mirrors)
            && wake.reynolds > SHEDDING_REYNOLDS
        {
            found.push(Finding {
                about: "separated-flow",
                message: format!(
                    "the air flows back behind a solid {:.2} mm thick (at {:.3}, {:.3}, {:.3} m) where the stream passes at Reynolds number {:.0} on that thickness; a wake that fast usually sheds vortices and carries more heat than this steady laminar answer. Set solver.turbulence to \"lvel\", or march the flow in time, before relying on these temperatures",
                    wake.thickness_m * 1e3,
                    wake.at_m[0],
                    wake.at_m[1],
                    wake.at_m[2],
                    wake.reynolds,
                ),
            });
        }
    }
    found.extend(radiation_left_out(scene, domain, mirrors, energy, gate)?);
    Ok(found)
}

/// A recirculating wake behind a solid.
struct Wake {
    reynolds: f64,
    thickness_m: f64,
    at_m: [f64; 3],
}

/// The wake with the largest Reynolds number, on the thickness of the solid
/// that makes it and the mean speed of the stream around it.
fn fastest_steady_wake(
    domain: &VoxelDomain,
    velocity_m_s: &[[f64; 3]],
    viscosity_m2_s: f64,
    mirrors: [bool; 6],
) -> Option<Wake> {
    let dims = domain.dims();
    let mut fastest: Option<Wake> = None;
    for axis in 0..3 {
        // Mean stream along `axis` in each layer of cells across it.
        let mut stream = vec![(0.0f64, 0.0f64); dims[axis]];
        for c in (0..domain.cell_count()).filter(|&c| domain.is_fluid(c)) {
            let layer = &mut stream[domain.coords(c)[axis]];
            let area = domain.face_area(c, axis);
            layer.0 += velocity_m_s[c][axis] * area;
            layer.1 += area;
        }
        for c in (0..domain.cell_count()).filter(|&c| domain.is_fluid(c)) {
            for sign in [1.0, -1.0] {
                // The neighbour the stream comes from: a solid here means `c`
                // is the first cell behind it.
                let upstream = 2 * axis + usize::from(sign < 0.0);
                let Some(solid) = domain.neighbor(c, upstream) else {
                    continue;
                };
                if domain.is_fluid(solid) || sign * velocity_m_s[c][axis] >= 0.0 {
                    continue;
                }
                let (flux, area) = stream[domain.coords(solid)[axis]];
                if area <= 0.0 || sign * flux <= 0.0 {
                    continue;
                }
                let Some(thickness_m) = thickness(domain, solid, axis, upstream ^ 1, mirrors)
                else {
                    continue;
                };
                let reynolds = (flux / area).abs() * thickness_m / viscosity_m2_s;
                if fastest.as_ref().is_none_or(|wake| reynolds > wake.reynolds) {
                    let [x, y, z] = domain.coords(solid);
                    fastest = Some(Wake {
                        reynolds,
                        thickness_m,
                        at_m: domain.center(x, y, z),
                    });
                }
            }
        }
    }
    fastest
}

/// How thick the solid is across the flow, at its downstream face `back`: the
/// shorter of the two runs of solid cells that share this face. A run doubles
/// at a symmetry plane, and one that spans the whole domain has no edge for
/// the air to pass.
fn thickness(
    domain: &VoxelDomain,
    solid: usize,
    axis: usize,
    back: usize,
    mirrors: [bool; 6],
) -> Option<f64> {
    let faces_the_wake = |c: usize| {
        !domain.is_fluid(c) && domain.neighbor(c, back).is_some_and(|n| domain.is_fluid(n))
    };
    (0..3)
        .filter(|&across| across != axis)
        .filter_map(|across| {
            let mut length = domain.widths(solid)[across];
            let (mut edges, mut mirrored) = (0, false);
            for side in [2 * across, 2 * across + 1] {
                let mut at = solid;
                loop {
                    match domain.neighbor(at, side) {
                        Some(next) if faces_the_wake(next) => {
                            length += domain.widths(next)[across];
                            at = next;
                        }
                        Some(_) => {
                            edges += 1;
                            break;
                        }
                        None => {
                            mirrored |= mirrors[side];
                            break;
                        }
                    }
                }
            }
            (edges > 0).then_some(if mirrored { 2.0 * length } else { length })
        })
        .min_by(f64::total_cmp)
}

/// Judge the radiation of a scene that never mentions an emissivity: how much
/// heat black surfaces would exchange at the solved temperatures.
fn radiation_left_out(
    scene: &Scene,
    domain: &VoxelDomain,
    mirrors: [bool; 6],
    energy: &EnergySolution,
    gate: &CancelGate,
) -> Result<Option<Finding>> {
    if scene.emissivity_declared {
        return Ok(None);
    }
    let taken_by_air: f64 = energy
        .solid_fluid_links
        .iter()
        .map(|&(solid, fluid, g)| {
            (g * (energy.temperature[solid] - energy.temperature[fluid])).max(0.0)
        })
        .sum();
    let exposed = energy.solid_fluid_links.len();
    if exposed == 0 || taken_by_air <= 0.0 {
        return Ok(None);
    }
    // Compact boxes have no surface temperature of their own.
    let blackness = scene
        .materials
        .iter()
        .map(|m| {
            if m.label == COMPACT_MATERIAL {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    let mut black = RadiationConfig::new(blackness, scene.surroundings_k());
    black.mirrors = mirrors;
    black.seed = scene.ray_seed;
    black.rays_per_face = (JUDGING_RAYS / exposed).clamp(4, 64);
    let exchange = SurfaceExchange::build(domain, &scene.materials, &black, gate)
        .map_err(|e| solver_failure(&e))?;
    let irradiation = exchange.irradiation(&energy.temperature);
    let radiated: f64 = exchange
        .sinks(&energy.temperature, &irradiation)
        .iter()
        .map(|sink| {
            (sink.conductance_w_k * (energy.temperature[sink.cell] - sink.temperature_k)).max(0.0)
        })
        .sum();
    if radiated <= RADIATION_SHARE * taken_by_air {
        return Ok(None);
    }
    Ok(Some(Finding {
        about: "radiation",
        message: format!(
            "no material declares an `emissivity`, so radiation is left out; at these temperatures black surfaces would radiate {radiated:.2e} W beside the {taken_by_air:.2e} W the air takes. Give each exposed material its emissivity (0 for one that truly does not radiate)"
        ),
    }))
}

#[cfg(test)]
mod tests {
    use fs_lbm::conjugate::Voxel;

    use super::*;

    /// A stream along +x past one block of solid, with backflow of `back` in
    /// the cell behind it.
    fn block(back: f64) -> (VoxelDomain, Vec<[f64; 3]>) {
        // 1 mm cells; the block is 2 cells thick (y) and spans z.
        let domain = VoxelDomain::from_fn(8, 6, 3, 1e-3, |p| {
            if p[0] > 2e-3 && p[0] < 4e-3 && p[1] > 2e-3 && p[1] < 4e-3 {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        })
        .unwrap();
        let velocity = (0..domain.cell_count())
            .map(|c| {
                let [x, y, _] = domain.coords(c);
                let behind = x == 4 && (2..4).contains(&y);
                let u = if !domain.is_fluid(c) {
                    0.0
                } else if behind {
                    back
                } else {
                    1.5
                };
                [u, 0.0, 0.0]
            })
            .collect();
        (domain, velocity)
    }

    #[test]
    fn a_wake_counts_only_where_the_air_flows_back() {
        let (domain, velocity) = block(-0.1);
        let wake = fastest_steady_wake(&domain, &velocity, 1.5e-5, [false; 6]).expect("a wake");
        // 1.5 m/s past 2 mm in air: Re = 200. The block spans z, so its 3 mm
        // there are not a thickness.
        assert!((wake.thickness_m - 2e-3).abs() < 1e-12);
        assert!((wake.reynolds - 200.0).abs() < 1e-9, "{}", wake.reynolds);
        let (domain, velocity) = block(0.1);
        assert!(fastest_steady_wake(&domain, &velocity, 1.5e-5, [false; 6]).is_none());
    }

    #[test]
    fn half_a_body_at_a_symmetry_plane_counts_whole() {
        let domain = VoxelDomain::from_fn(6, 4, 1, 1e-3, |p| {
            if p[0] < 2e-3 && p[1] < 1e-3 {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        })
        .unwrap();
        let velocity: Vec<[f64; 3]> = (0..domain.cell_count())
            .map(|c| {
                let [x, y, _] = domain.coords(c);
                [if x == 2 && y == 0 { -0.1 } else { 1.0 }, 0.0, 0.0]
            })
            .collect();
        let wall = fastest_steady_wake(&domain, &velocity, 1e-5, [false; 6]).expect("a step");
        let mirrored = fastest_steady_wake(
            &domain,
            &velocity,
            1e-5,
            [false, false, true, false, true, true],
        )
        .expect("a plate");
        assert!((wall.thickness_m - 1e-3).abs() < 1e-12);
        assert!((mirrored.thickness_m - 2e-3).abs() < 1e-12);
    }
}
