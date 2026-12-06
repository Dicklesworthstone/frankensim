//! Canonical s-expression / JSON AST codec for the `.fsim` v18 optional
//! `(scenario-assembly ...)` section (bead `frankensim-rc-1109-root-3gc12.11.6`).

use fs_scenario::assembly::ReferenceState;

use super::*;
use crate::spec::{
    ProjectConfigurationState, ProjectNoteBinding, ProjectParameterAssignment,
    ProjectPerformanceSection, ScenarioAssemblySection, parse_reference_state,
    reference_state_slug,
};

pub(super) fn lower(section: &ScenarioAssemblySection) -> Result<Node, ProjectError> {
    let mut items = vec![
        sym("scenario-assembly"),
        kw("reference-state"),
        text(reference_state_slug(section.reference_state)),
        kw("gravity"),
        qty_vec3(section.gravity)?,
        kw("ambient-temperature"),
        qty(section.ambient_temperature)?,
        kw("ambient-pressure"),
        qty(section.ambient_pressure)?,
    ];
    if let Some(rh) = section.relative_humidity {
        items.push(kw("relative-humidity"));
        items.push(qty(rh)?);
    }
    if let Some(medium) = &section.fluid_medium {
        items.push(kw("fluid-medium"));
        items.push(text(medium));
    }
    if !section.configurations.is_empty() {
        let mut cfgs = vec![sym("configurations")];
        for cfg in &section.configurations {
            let mut assigns = vec![sym("assignments")];
            for a in &cfg.assignments {
                assigns.push(list(vec![
                    sym("assign"),
                    kw("entity"),
                    text(&a.entity),
                    kw("parameter"),
                    text(&a.parameter),
                    kw("value"),
                    qty(a.value)?,
                ]));
            }
            cfgs.push(list(vec![
                sym("configuration"),
                kw("name"),
                text(&cfg.name),
                kw("rationale"),
                text(&cfg.rationale),
                kw("assignments"),
                list(assigns),
            ]));
        }
        items.push(kw("configurations"));
        items.push(list(cfgs));
    }
    if let Some(perf) = &section.performance {
        let mut notes = vec![sym("note-bindings")];
        for nb in &perf.note_bindings {
            notes.push(list(vec![
                sym("note"),
                kw("channel"),
                int(i64::from(nb.channel)),
                kw("note"),
                int(i64::from(nb.note)),
                kw("configuration"),
                text(&nb.configuration),
            ]));
        }
        items.push(kw("performance"));
        items.push(list(vec![
            sym("performance"),
            kw("source"),
            text(&perf.source),
            kw("control-rate-hz"),
            int(i64::from(perf.control_rate_hz)),
            kw("observation-prior"),
            text(&perf.observation_prior),
            kw("midi-hex"),
            text(&perf.midi_hex),
            kw("note-bindings"),
            list(notes),
        ]));
    }
    Ok(list(items))
}

fn expect_u32_field(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> u32 {
    match node {
        Some(Node {
            kind: NodeKind::Int(v),
            ..
        }) => u32::try_from(*v).unwrap_or_else(|_| {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` integer {v} is out of u32 range"),
                fix: "provide a nonnegative integer fitting u32".to_string(),
            });
            0
        }),
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` expected an integer"),
                fix: "provide an integer value".to_string(),
            });
            0
        }
    }
}

fn expect_u8_field(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> u8 {
    match node {
        Some(Node {
            kind: NodeKind::Int(v),
            ..
        }) => u8::try_from(*v).unwrap_or_else(|_| {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` integer {v} is out of u8 range"),
                fix: "provide a nonnegative integer fitting u8".to_string(),
            });
            255
        }),
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` expected an integer"),
                fix: "provide an integer value".to_string(),
            });
            255
        }
    }
}

pub(super) fn read(body: &[Node], out: &mut Vec<Violation>) -> ScenarioAssemblySection {
    let pairs = read_pairs(
        body,
        "scenario-assembly",
        &[
            "reference-state",
            "gravity",
            "ambient-temperature",
            "ambient-pressure",
            "relative-humidity",
            "fluid-medium",
            "configurations",
            "performance",
        ],
        out,
    );
    let ref_slug = expect_str(
        field(&pairs, "reference-state"),
        "scenario-assembly.reference-state",
        out,
    );
    let reference_state = parse_reference_state(&ref_slug).unwrap_or_else(|| {
        out.push(Violation {
            code: "project-scenario-assembly-reference-state",
            what: format!("unknown scenario-assembly reference-state `{ref_slug}`"),
            fix: "use one of `unloaded`, `strung`, `assembled`, `played`".to_string(),
        });
        ReferenceState::Assembled
    });
    let gravity = expect_qty_vec3(field(&pairs, "gravity"), "scenario-assembly.gravity", out);
    let ambient_temperature = expect_qty(
        field(&pairs, "ambient-temperature"),
        "scenario-assembly.ambient-temperature",
        out,
    );
    let ambient_pressure = expect_qty(
        field(&pairs, "ambient-pressure"),
        "scenario-assembly.ambient-pressure",
        out,
    );
    let relative_humidity = field(&pairs, "relative-humidity").map(|n| {
        expect_qty(
            Some(n),
            "scenario-assembly.relative-humidity",
            out,
        )
    });
    let fluid_medium = field(&pairs, "fluid-medium").map(|n| {
        expect_str(Some(n), "scenario-assembly.fluid-medium", out)
    });
    let configurations = field(&pairs, "configurations")
        .map(|n| read_configurations(n, out))
        .unwrap_or_default();
    let performance = field(&pairs, "performance").map(|n| read_performance(n, out));
    ScenarioAssemblySection {
        reference_state,
        gravity,
        ambient_temperature,
        ambient_pressure,
        relative_humidity,
        fluid_medium,
        configurations,
        performance,
    }
}

fn read_configurations(node: &Node, out: &mut Vec<Violation>) -> Vec<ProjectConfigurationState> {
    let Some(("configurations", rows)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "scenario-assembly.configurations must be `(configurations ...)`".to_string(),
            fix: "declare `(configurations (configuration ...))`".to_string(),
        });
        return Vec::new();
    };
    let mut out_cfgs = Vec::new();
    for row in rows {
        let Some(("configuration", inner)) = section_name(row) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "configuration row must be `(configuration ...)`".to_string(),
                fix: "declare `(configuration :name ... :rationale ... :assignments (...))`"
                    .to_string(),
            });
            continue;
        };
        let pairs = read_pairs(
            inner,
            "configuration",
            &["name", "rationale", "assignments"],
            out,
        );
        let name = expect_str(field(&pairs, "name"), "configuration.name", out);
        let rationale = expect_str(field(&pairs, "rationale"), "configuration.rationale", out);
        let assignments = field(&pairs, "assignments")
            .map(|n| read_assignments(n, out))
            .unwrap_or_default();
        out_cfgs.push(ProjectConfigurationState {
            name,
            rationale,
            assignments,
        });
    }
    out_cfgs
}

fn read_assignments(node: &Node, out: &mut Vec<Violation>) -> Vec<ProjectParameterAssignment> {
    let Some(("assignments", rows)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "configuration.assignments must be `(assignments ...)`".to_string(),
            fix: "declare `(assignments (assign :entity ... :parameter ... :value ...))`".to_string(),
        });
        return Vec::new();
    };
    let mut assigns = Vec::new();
    for row in rows {
        let Some(("assign", inner)) = section_name(row) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "assignment row must be `(assign ...)`".to_string(),
                fix: "declare `(assign :entity ... :parameter ... :value ...)`".to_string(),
            });
            continue;
        };
        let pairs = read_pairs(inner, "assign", &["entity", "parameter", "value"], out);
        assigns.push(ProjectParameterAssignment {
            entity: expect_str(field(&pairs, "entity"), "assign.entity", out),
            parameter: expect_str(field(&pairs, "parameter"), "assign.parameter", out),
            value: expect_qty(field(&pairs, "value"), "assign.value", out),
        });
    }
    assigns
}

fn read_performance(node: &Node, out: &mut Vec<Violation>) -> ProjectPerformanceSection {
    let Some(("performance", inner)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "scenario-assembly.performance must be `(performance ...)`".to_string(),
            fix: "declare `(performance :source ... :control-rate-hz ... :observation-prior ... :midi-hex ... :note-bindings ...)`".to_string(),
        });
        return ProjectPerformanceSection {
            source: String::new(),
            control_rate_hz: 0,
            observation_prior: String::new(),
            midi_hex: String::new(),
            note_bindings: Vec::new(),
        };
    };
    let pairs = read_pairs(
        inner,
        "performance",
        &[
            "source",
            "control-rate-hz",
            "observation-prior",
            "midi-hex",
            "note-bindings",
        ],
        out,
    );
    let note_bindings = field(&pairs, "note-bindings")
        .map(|n| read_note_bindings(n, out))
        .unwrap_or_default();
    ProjectPerformanceSection {
        source: expect_str(field(&pairs, "source"), "performance.source", out),
        control_rate_hz: expect_u32_field(
            field(&pairs, "control-rate-hz"),
            "performance.control-rate-hz",
            out,
        ),
        observation_prior: expect_str(
            field(&pairs, "observation-prior"),
            "performance.observation-prior",
            out,
        ),
        midi_hex: expect_str(field(&pairs, "midi-hex"), "performance.midi-hex", out),
        note_bindings,
    }
}

fn read_note_bindings(node: &Node, out: &mut Vec<Violation>) -> Vec<ProjectNoteBinding> {
    let Some(("note-bindings", rows)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "performance.note-bindings must be `(note-bindings ...)`".to_string(),
            fix: "declare `(note-bindings (note :channel ... :note ... :configuration ...))`".to_string(),
        });
        return Vec::new();
    };
    let mut bindings = Vec::new();
    for row in rows {
        let Some(("note", inner)) = section_name(row) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "note-binding row must be `(note ...)`".to_string(),
                fix: "declare `(note :channel ... :note ... :configuration ...)`".to_string(),
            });
            continue;
        };
        let pairs = read_pairs(inner, "note", &["channel", "note", "configuration"], out);
        bindings.push(ProjectNoteBinding {
            channel: expect_u8_field(field(&pairs, "channel"), "note.channel", out),
            note: expect_u8_field(field(&pairs, "note"), "note.note", out),
            configuration: expect_str(field(&pairs, "configuration"), "note.configuration", out),
        });
    }
    bindings
}
