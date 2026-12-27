//! Stationary plane sections for `system`. The conduction owner validates the
//! tiling and assembles, solves and samples it. No time step or slab depth.

use std::collections::BTreeMap;
use std::time::Instant;

use fs_conduction::LinearConfig;
use fs_conduction::assemble::plane::{Condition, Probe, Region, Section, Segment, Solution};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

use super::super::{J, SceneOptions, fields, object, positive, refusal};
use crate::{CommandOutput, exit};

pub(crate) const SCHEMA: &str = "frankensim.system.plane-section.v1";

fn named<'a>(root: &'a J, key: &str) -> Result<&'a [(String, J)], String> {
    let entries = root
        .get(key)
        .and_then(J::as_object)
        .ok_or_else(|| format!("{key} must be an object keyed by name"))?;
    if entries.iter().any(|(name, _)| name.trim().is_empty()) {
        return Err(format!("{key} contains an empty name"));
    }
    Ok(entries)
}

fn pair(row: &J, key: &str, name: &str) -> Result<[f64; 2], String> {
    if let Some([x, y]) = row.get(key).and_then(J::as_array)
        && let (Some(x), Some(y)) = (x.as_f64(), y.as_f64())
        && x.is_finite()
        && y.is_finite()
    {
        return Ok([x, y]);
    }
    Err(format!(
        "{name}.{key} needs two finite coordinates in metres"
    ))
}

fn budget(row: &J, key: &str, cap: usize) -> Result<usize, String> {
    row.get(key)
        .and_then(J::number_raw)
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|v| (1..=cap).contains(v))
        .ok_or_else(|| format!("budget.{key} must be an integer in 1..={cap}"))
}

fn section(root: &J) -> Result<(Section, f64), String> {
    fields(
        root,
        &[
            "schema",
            "materials",
            "regions",
            "segments",
            "probes",
            "spacing_m",
            "budget",
        ],
        "plane section",
    )?;
    let limits = root.get("budget").ok_or("missing budget")?;
    fields(
        limits,
        &[
            "max_cells",
            "relative_tolerance",
            "max_iterations",
            "wall_s",
        ],
        "budget",
    )?;
    let wall = positive(limits, "wall_s", "budget")?;
    let mut input = Section {
        regions: Vec::new(),
        segments: Vec::new(),
        probes: Vec::new(),
        spacing_m: positive(root, "spacing_m", "plane section")?,
        max_cells: budget(limits, "max_cells", 262_144)?,
        linear: LinearConfig {
            tolerance: positive(limits, "relative_tolerance", "budget")?,
            max_iterations: budget(limits, "max_iterations", 1_000_000)?,
            ..LinearConfig::default()
        },
    };
    let mut materials = BTreeMap::new();
    for (name, row) in named(root, "materials")? {
        fields(row, &["conductivity_w_m_k", "source"], name)?;
        if row.str_field("source").is_none_or(|s| s.trim().is_empty()) {
            return Err(format!("material {name} needs a conductivity source"));
        }
        materials.insert(name.as_str(), positive(row, "conductivity_w_m_k", name)?);
    }
    let mut regions = BTreeMap::new();
    for (name, row) in named(root, "regions")? {
        fields(row, &["min_m", "max_m", "material"], name)?;
        let &k = row
            .str_field("material")
            .and_then(|m| materials.get(m))
            .ok_or_else(|| format!("region {name} needs a known material"))?;
        regions.insert(name.as_str(), input.regions.len());
        input.regions.push(Region {
            min_m: pair(row, "min_m", name)?,
            max_m: pair(row, "max_m", name)?,
            conductivity_w_m_k: k,
        });
    }
    for (name, row) in named(root, "segments")? {
        let h = |key| positive(row, key, name);
        let condition = match row.str_field("kind") {
            Some("insulated") => {
                fields(row, &["from_m", "to_m", "kind"], name)?;
                Condition::Insulated
            }
            Some("fixed") => {
                fields(row, &["from_m", "to_m", "kind", "temperature_k"], name)?;
                Condition::Fixed {
                    temperature_k: h("temperature_k")?,
                }
            }
            Some("film") => {
                let coefficient_w_m2_k = if row.get("resistance_m2_k_w").is_some() {
                    fields(
                        row,
                        &["from_m", "to_m", "kind", "bath_k", "resistance_m2_k_w"],
                        name,
                    )?;
                    h("resistance_m2_k_w")?.recip()
                } else {
                    fields(
                        row,
                        &["from_m", "to_m", "kind", "bath_k", "coefficient_w_m2_k"],
                        name,
                    )?;
                    h("coefficient_w_m2_k")?
                };
                Condition::Film {
                    coefficient_w_m2_k,
                    bath_k: h("bath_k")?,
                }
            }
            Some("contact") => {
                fields(row, &["from_m", "to_m", "kind", "resistance_m2_k_w"], name)?;
                Condition::Contact {
                    resistance_m2_k_w: h("resistance_m2_k_w")?,
                }
            }
            _ => {
                return Err(format!(
                    "segment {name} needs kind insulated, fixed, film or contact"
                ));
            }
        };
        input.segments.push(Segment {
            from_m: pair(row, "from_m", name)?,
            to_m: pair(row, "to_m", name)?,
            condition,
        });
    }
    for (name, row) in named(root, "probes")? {
        fields(row, &["point_m", "region"], name)?;
        let region = row
            .get("region")
            .map(|region| {
                region
                    .as_str()
                    .and_then(|r| regions.get(r))
                    .copied()
                    .ok_or_else(|| format!("probe {name} needs a known region"))
            })
            .transpose()?;
        input.probes.push(Probe {
            point_m: pair(row, "point_m", name)?,
            region,
        });
    }
    Ok((input, wall))
}

pub(in crate::system_command) fn run(
    root: &J,
    text: &str,
    options: &SceneOptions<'_>,
    json: bool,
) -> CommandOutput {
    if options.until_s.is_some()
        || options.whole_steps
        || options.checkpoint.is_some()
        || options.resume.is_some()
        || options.resume_root.is_some()
    {
        return refusal(
            exit::USAGE,
            "system-usage",
            "a steady section has no time horizon or checkpoint",
            json,
        );
    }
    let start = std::time::Instant::now();
    let (input, wall_s) = match section(root) {
        Ok(s) => s,
        Err(e) => return refusal(exit::INPUT, "system-section-input", &e, json),
    };
    let end = match crate::voi_settle::deadline(start, wall_s) {
        Ok(end) => end,
        Err(e) => return refusal(exit::INPUT, "system-section-input", &e.what, json),
    };
    let (nodes, triangles, answer) = match solve(&input, options.validate, end) {
        Ok(result) => result,
        Err((code, kind, detail)) => return refusal(code, kind, &detail, json),
    };
    let hash = fs_blake3::hash_bytes(text.as_bytes()).to_hex();
    render(root, &input, nodes, triangles, answer, hash, json)
}

fn solve(
    input: &Section,
    validate: bool,
    end: Instant,
) -> Result<(usize, usize, Option<Solution>), (u8, &'static str, String)> {
    let gate = CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let result = crate::assembly_run::with_wall_limit(
        &gate,
        end.saturating_duration_since(std::time::Instant::now())
            .as_secs_f64(),
        || {
            pool.scope(|arena| {
                let key = StreamKey {
                    seed: 0,
                    kernel_id: 0x5953,
                    tile: 0,
                    iteration: 0,
                };
                let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
                let mesh = input.mesh(&cx)?;
                let answer = (!validate).then(|| mesh.solve(&cx)).transpose()?;
                Ok::<_, fs_conduction::ConductionError>((mesh.nodes(), mesh.triangles(), answer))
            })
        },
    );
    if gate.is_requested() || std::time::Instant::now() >= end {
        return Err((
            exit::BUDGET,
            "system-section-budget",
            "section wall budget exhausted".into(),
        ));
    }
    result.map_err(|e| (exit::REFUSED, "system-section", e.to_string()))
}

/// Read the same coordinates and signs as `system`, in the requested order.
pub(crate) fn study_section(
    root: &J,
    probes: &[String],
    validate: bool,
    study_end: Instant,
) -> Result<Vec<f64>, String> {
    if root.str_field("schema") != Some(SCHEMA) {
        return Err(format!("a system study needs a steady {SCHEMA} scene"));
    }
    let start = Instant::now();
    let (input, wall) = section(root)?;
    let end = crate::voi_settle::deadline(start, wall)
        .map_err(|e| e.what)?
        .min(study_end);
    let (_, _, solution) = solve(&input, validate, end).map_err(|(_, _, why)| why)?;
    let mut values = Vec::with_capacity(probes.len());
    for probe in probes {
        let missing = || format!("no system result named {probe:?}");
        let (field, name) = probe.split_once('.').ok_or_else(missing)?;
        let temperature = field == "temperatures_k";
        let group = if temperature { "probes" } else { "segments" };
        let i = named(root, group)?
            .iter()
            .position(|(key, _)| key == name)
            .ok_or_else(missing)?;
        if !temperature {
            let contact = matches!(input.segments[i].condition, Condition::Contact { .. });
            let expected = if contact { "contact_w_m" } else { "outward_w_m" };
            if field != expected {
                return Err(missing());
            }
        }
        if let Some(s) = &solution {
            let value = if temperature {
                s.temperatures_k[i]
            } else {
                s.flows_w_m[i]
            };
            if !value.is_finite() {
                return Err(format!("non-finite reading at {probe:?}"));
            }
            values.push(value);
        }
    }
    Ok(values)
}

fn render(
    root: &J,
    input: &Section,
    nodes: usize,
    triangles: usize,
    answer: Option<Solution>,
    hash: String,
    json: bool,
) -> CommandOutput {
    let status = if answer.is_none() {
        "validated"
    } else {
        "completed"
    };
    let mut stdout = if json {
        format!(
            r#"{{"schema":"frankensim.system.plane-section.result.v1","command":"system","status":"{status}","input_hash":"{hash}","nodes":{nodes},"triangles":{triangles}"#
        )
    } else {
        format!("status={status} nodes={nodes} triangles={triangles} input_hash={hash}\n")
    };
    if let Some(s) = answer {
        let names = |key| {
            named(root, key)
                .expect("validated section")
                .iter()
                .map(|(k, _)| k.clone())
        };
        let temperatures = object(names("probes").zip(s.temperatures_k));
        let flows = |contacts| {
            object(
                names("segments")
                    .zip(s.flows_w_m.iter().copied())
                    .zip(&input.segments)
                    .filter(|(_, edge)| {
                        matches!(edge.condition, Condition::Contact { .. }) == contacts
                    })
                    .map(|(pair, _)| pair),
            )
        };
        let (exterior, contacts) = (flows(false), flows(true));
        let (iters, residual, balance) = (s.iterations, s.relative_residual, s.balance_w_m);
        stdout.push_str(&if json {
            format!(r#","iterations":{iters},"relative_residual":{residual},"balance_w_m":{balance},"outward_w_m":{exterior},"contact_w_m":{contacts},"temperatures_k":{temperatures}"#)
        } else {
            format!("iterations={iters} relative_residual={residual} balance_w_m={balance}\noutward_w_m={exterior}\ncontact_w_m={contacts}\ntemperatures_k={temperatures}\n")
        });
    }
    if json {
        stdout.push_str("}\n");
    }
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
