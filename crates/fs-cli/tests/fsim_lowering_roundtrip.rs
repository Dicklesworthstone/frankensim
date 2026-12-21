//! Zero-mock round-trip and edit-sensitivity tests for `workflow_fsim_lowering`
//! (bead `frankensim-rc-1109-root-3gc12.29.2`).
//!
//! Proves:
//! 1. Newly emitted `.fsim` scenes contain ZERO `(source-json ...)` shadow
//!    payloads and round-trip every scene in `examples/cooling-cht/*.json` and
//!    every `*.request.json` fixture in `tests/kitchen_wasm_parity/` losslessly.
//! 2. Editing visible `.fsim` clauses (`:k_w_m_k 200` -> `2` in
//!    `compact-board.fsim`, `:width 4.88m` -> `6.5m` in `mall_qsr_400.fsim`)
//!    ACTUALLY CHANGES the solved temperatures / kitchen report and matches
//!    running the equivalently edited JSON bit-for-bit.
//! 3. Legacy `.fsim` files carrying `(source-json ...)` refuse fail-closed
//!    (`lifting-clause-payload-mismatch`) naming the first differing clause and
//!    showing both values whenever any visible clause is edited.
//! 4. Wrong SI units and unknown clauses refuse fail-closed.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use fs_blake3::hash_bytes;
use fs_cli::exit;
use fs_cli::workflow_fsim_lowering::{
    CHT_LOWERING_SCHEMA, KITCHEN_LOWERING_SCHEMA, lift_fsim_to_json,
    lower_cooling_cht_json_to_fsim, lower_kitchen_run_json_to_fsim,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "frankensim-29-2-lowering-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Minimal semantic JSON parser for order-independent equality comparison
/// (comparing parsed numbers numerically rather than raw spelling).
#[derive(Debug, Clone)]
enum Val {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Val>),
    Obj(BTreeMap<String, Val>),
}

impl Val {
    fn semantic_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Num(a), Self::Num(b)) => {
                (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
            }
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Arr(a), Self::Arr(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.semantic_eq(y))
            }
            (Self::Obj(a), Self::Obj(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|((ka, va), (kb, vb))| ka == kb && va.semantic_eq(vb))
            }
            _ => false,
        }
    }

    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Obj(m) => m.get(key),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
}

struct MiniJson<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MiniJson<'a> {
    fn parse(text: &'a str) -> Val {
        let mut p = Self {
            bytes: text.as_bytes(),
            pos: 0,
        };
        p.ws();
        p.val()
    }

    fn ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn val(&mut self) -> Val {
        self.ws();
        match self.bytes[self.pos] {
            b'{' => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                self.ws();
                if self.bytes[self.pos] == b'}' {
                    self.pos += 1;
                    return Val::Obj(map);
                }
                loop {
                    self.ws();
                    let k = self.string();
                    self.ws();
                    assert_eq!(self.bytes[self.pos], b':');
                    self.pos += 1;
                    let v = self.val();
                    map.insert(k, v);
                    self.ws();
                    if self.bytes[self.pos] == b',' {
                        self.pos += 1;
                    } else {
                        assert_eq!(self.bytes[self.pos], b'}');
                        self.pos += 1;
                        break;
                    }
                }
                Val::Obj(map)
            }
            b'[' => {
                self.pos += 1;
                let mut arr = Vec::new();
                self.ws();
                if self.bytes[self.pos] == b']' {
                    self.pos += 1;
                    return Val::Arr(arr);
                }
                loop {
                    arr.push(self.val());
                    self.ws();
                    if self.bytes[self.pos] == b',' {
                        self.pos += 1;
                    } else {
                        assert_eq!(self.bytes[self.pos], b']');
                        self.pos += 1;
                        break;
                    }
                }
                Val::Arr(arr)
            }
            b'"' => Val::Str(self.string()),
            b't' => {
                self.pos += 4;
                Val::Bool(true)
            }
            b'f' => {
                self.pos += 5;
                Val::Bool(false)
            }
            b'n' => {
                self.pos += 4;
                Val::Null
            }
            _ => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && !matches!(
                        self.bytes[self.pos],
                        b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t'
                    )
                {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
                Val::Num(s.parse::<f64>().unwrap())
            }
        }
    }

    fn string(&mut self) -> String {
        assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                break;
            }
            if b == b'\\' {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            } else {
                out.push(b as char);
            }
        }
        out
    }
}

#[test]
fn all_cooling_cht_and_kitchen_fixtures_roundtrip_without_shadow_payload() {
    let root = repo_root();

    // 1. Every scene in examples/cooling-cht/*.json.
    let mut cht_count = 0usize;
    for entry in std::fs::read_dir(root.join("examples/cooling-cht")).expect("read cooling-cht") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let raw = std::fs::read_to_string(&path).expect("read json");
        let fsim = lower_cooling_cht_json_to_fsim(&raw)
            .unwrap_or_else(|e| panic!("lowering {} failed: {e}", path.display()));
        assert!(
            !fsim.contains("source-json") && !fsim.contains(":payload"),
            "{} must emit payload-free .fsim",
            path.display()
        );
        let (schema, lifted) = lift_fsim_to_json(&fsim)
            .unwrap_or_else(|e| panic!("lifting {} failed: {e}", path.display()));
        assert_eq!(schema, CHT_LOWERING_SCHEMA);
        let orig_v = MiniJson::parse(&raw);
        let lift_v = MiniJson::parse(&lifted);
        assert!(
            orig_v.semantic_eq(&lift_v),
            "round-trip semantic mismatch for {}:\norig={orig_v:?}\nlifted={lift_v:?}",
            path.display()
        );
        cht_count += 1;
    }
    assert!(cht_count >= 9, "expected >= 9 cooling-cht examples, got {cht_count}");

    // 2. Every *.request.json in crates/fs-cli/tests/kitchen_wasm_parity/.
    let mut kitchen_count = 0usize;
    let kdir = root.join("crates/fs-cli/tests/kitchen_wasm_parity");
    for entry in std::fs::read_dir(&kdir).expect("read kitchen_wasm_parity") {
        let path = entry.expect("entry").path();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !name.ends_with(".request.json") {
            continue;
        }
        let raw = std::fs::read_to_string(&path).expect("read kitchen request");
        let fsim = lower_kitchen_run_json_to_fsim(&raw)
            .unwrap_or_else(|e| panic!("lowering {} failed: {e}", path.display()));
        assert!(
            !fsim.contains("source-json") && !fsim.contains(":payload"),
            "{} must emit payload-free .fsim",
            path.display()
        );
        let (schema, lifted) = lift_fsim_to_json(&fsim)
            .unwrap_or_else(|e| panic!("lifting {} failed: {e}", path.display()));
        assert_eq!(schema, KITCHEN_LOWERING_SCHEMA);
        let orig_v = MiniJson::parse(&raw);
        let lift_v = MiniJson::parse(&lifted);
        assert!(
            orig_v.semantic_eq(&lift_v),
            "round-trip semantic mismatch for {}",
            path.display()
        );
        kitchen_count += 1;
    }
    assert!(kitchen_count >= 10, "expected >= 10 kitchen fixtures, got {kitchen_count}");
}

#[test]
fn editing_emitted_cooling_cht_and_kitchen_fsim_changes_solved_answer_and_matches_edited_json() {
    let root = repo_root();
    let dir = temp_dir("edit_sensitivity");

    // --- Part A: compact-board.json exact 2026-12-21 reality-check reproducer ---
    let orig_json_path = root.join("examples/cooling-cht/compact-board.json");
    let orig_json = std::fs::read_to_string(&orig_json_path).expect("read compact-board");
    let orig_fsim_path = dir.join("compact-board.fsim");

    let run_orig = fs_cli::run([
        "--json".into(),
        "cooling-cht".into(),
        orig_json_path.to_string_lossy().into_owned(),
        "--emit-fsim".into(),
        orig_fsim_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(run_orig.exit_code, exit::SUCCESS, "stderr={}", run_orig.stderr);
    let fsim_orig = std::fs::read_to_string(&orig_fsim_path).expect("emitted fsim");
    assert!(
        !fsim_orig.contains("source-json"),
        "newly emitted .fsim must not embed source-json payload"
    );
    assert!(fsim_orig.contains(":k_w_m_k 200"), "{fsim_orig}");

    // Edit `:k_w_m_k 200` -> `:k_w_m_k 2` in BOTH the .fsim and the JSON.
    let edited_fsim = fsim_orig.replacen(":k_w_m_k 200", ":k_w_m_k 2", 1);
    assert_ne!(edited_fsim, fsim_orig);
    let edited_fsim_path = dir.join("compact-board-k2.fsim");
    std::fs::write(&edited_fsim_path, &edited_fsim).expect("write edited fsim");

    let edited_json = orig_json.replacen("\"conductivity_w_m_k\": 200", "\"conductivity_w_m_k\": 2", 1);
    assert_ne!(edited_json, orig_json);
    let edited_json_path = dir.join("compact-board-k2.json");
    std::fs::write(&edited_json_path, &edited_json).expect("write edited json");

    let run_edited_fsim = fs_cli::run([
        "--json".into(),
        "cooling-cht".into(),
        edited_fsim_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        run_edited_fsim.exit_code,
        exit::SUCCESS,
        "stderr={}",
        run_edited_fsim.stderr
    );
    let run_edited_json = fs_cli::run([
        "--json".into(),
        "cooling-cht".into(),
        edited_json_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        run_edited_json.exit_code,
        exit::SUCCESS,
        "stderr={}",
        run_edited_json.stderr
    );

    let v_orig = MiniJson::parse(&run_orig.stdout);
    let v_ed_fsim = MiniJson::parse(&run_edited_fsim.stdout);
    let v_ed_json = MiniJson::parse(&run_edited_json.stdout);
    let t_orig = v_orig.get("max_solid_temperature_k").and_then(Val::as_f64).expect("t_orig");
    let t_ed_fsim = v_ed_fsim.get("max_solid_temperature_k").and_then(Val::as_f64).expect("t_ed_fsim");
    let t_ed_json = v_ed_json.get("max_solid_temperature_k").and_then(Val::as_f64).expect("t_ed_json");

    eprintln!(
        "compact-board edit check: k=200 T_max={t_orig:.6} K -> k=2 .fsim T_max={t_ed_fsim:.6} K (edited JSON={t_ed_json:.6} K)"
    );
    assert!(
        (t_ed_fsim - t_orig).abs() > 1e-4,
        "editing :k_w_m_k 200 -> 2 MUST change solved max_solid_temperature_k! orig={t_orig}, edited={t_ed_fsim}"
    );
    assert_eq!(
        t_ed_fsim.to_bits(),
        t_ed_json.to_bits(),
        "edited .fsim must match edited JSON bit-for-bit"
    );

    // --- Part B: kitchen-run edit sensitivity (`mall_qsr_400.request.json`) ---
    let k_orig_path = root.join("crates/fs-cli/tests/kitchen_wasm_parity/mall_qsr_400.request.json");
    let k_orig_json = std::fs::read_to_string(&k_orig_path).expect("read kitchen");
    let k_fsim_path = dir.join("mall_qsr_400.fsim");
    let k_out_orig = dir.join("k_out_orig");
    let k_run_orig = fs_cli::run([
        "--json".into(),
        "kitchen-run".into(),
        k_orig_path.to_string_lossy().into_owned(),
        k_out_orig.to_string_lossy().into_owned(),
        "--emit-fsim".into(),
        k_fsim_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(k_run_orig.exit_code, exit::SUCCESS, "stderr={}", k_run_orig.stderr);
    let k_fsim = std::fs::read_to_string(&k_fsim_path).expect("read kitchen fsim");
    assert!(k_fsim.contains(":width 4.88m"), "{k_fsim}");

    let k_edited_fsim = k_fsim.replacen(":width 4.88m", ":width 6.5m", 1);
    let k_edited_fsim_path = dir.join("mall_qsr_400_w65.fsim");
    std::fs::write(&k_edited_fsim_path, &k_edited_fsim).expect("write edited kitchen fsim");

    let k_edited_json = k_orig_json.replacen("\"width_mm\":4880", "\"width_mm\":6500", 1);
    assert_ne!(k_edited_json, k_orig_json);
    let k_edited_json_path = dir.join("mall_qsr_400_w65.request.json");
    std::fs::write(&k_edited_json_path, &k_edited_json).expect("write edited kitchen json");

    let k_out_ed_fsim = dir.join("k_out_ed_fsim");
    let k_out_ed_json = dir.join("k_out_ed_json");
    let k_run_ed_fsim = fs_cli::run([
        "--json".into(),
        "kitchen-run".into(),
        k_edited_fsim_path.to_string_lossy().into_owned(),
        k_out_ed_fsim.to_string_lossy().into_owned(),
    ]);
    let k_run_ed_json = fs_cli::run([
        "--json".into(),
        "kitchen-run".into(),
        k_edited_json_path.to_string_lossy().into_owned(),
        k_out_ed_json.to_string_lossy().into_owned(),
    ]);
    assert_eq!(k_run_ed_fsim.exit_code, exit::SUCCESS, "stderr={}", k_run_ed_fsim.stderr);
    assert_eq!(k_run_ed_json.exit_code, exit::SUCCESS, "stderr={}", k_run_ed_json.stderr);

    let orig_rep = std::fs::read(k_out_orig.join(fs_cli::kitchen_run::KITCHEN_RUN_REPORT_FILE))
        .expect("orig report");
    let ed_fsim_rep =
        std::fs::read(k_out_ed_fsim.join(fs_cli::kitchen_run::KITCHEN_RUN_REPORT_FILE))
            .expect("ed fsim report");
    let ed_json_rep =
        std::fs::read(k_out_ed_json.join(fs_cli::kitchen_run::KITCHEN_RUN_REPORT_FILE))
            .expect("ed json report");
    assert_ne!(orig_rep, ed_fsim_rep, "editing :width 4.88m -> 6.5m must change kitchen report");
    assert_eq!(ed_fsim_rep, ed_json_rep, "edited kitchen .fsim report must match edited JSON byte-for-byte");
}

#[test]
fn legacy_source_json_refuses_edited_visible_clauses_and_bad_units_or_unknown_clauses_refuse() {
    let raw_json = r#"{"schema":"frankensim.cooling-cht.v1","size_m":[0.01,0.004,0.002],"voxel_m":0.001,"materials":[{"name":"board","conductivity_w_m_k":200}],"solids":[{"material":"board","min_m":[0,0,0],"max_m":[0.01,0.001,0.002]}],"faces":{"x-":{"type":"inlet","velocity_m_s":[0.1,0,0],"temperature_k":300}}}"#;
    let digest = hash_bytes(raw_json.as_bytes()).to_hex();
    let escaped_payload = raw_json.replace('\\', "\\\\").replace('"', "\\\"");

    // Valid legacy file with matching visible clauses + matching payload lifts cleanly.
    let legacy_ok = format!(
        "(assembly cooling-cht-scene\n\
         \x20 (provenance :schema \"frankensim.cooling-cht.v1\" :blake3 \"{digest}\")\n\
         \x20 (domain :lx 0.01m :ly 0.004m :lz 0.002m :voxel 0.001m :fluid \"explicit-fluid\")\n\
         \x20 (material :name \"board\" :k_w_m_k 200)\n\
         \x20 (part :id 0 :name \"solid\" :material \"board\" :box (0m 0m 0m) (0.01m 0.001m 0.002m))\n\
         \x20 (boundary :face \"x-\" :kind \"inlet\")\n\
         \x20 (source-json :schema \"frankensim.cooling-cht.v1\" :blake3 \"{digest}\" :payload \"{escaped_payload}\")\n\
         )\n"
    );
    let (schema, lifted) = lift_fsim_to_json(&legacy_ok).expect("unmodified legacy file lifts");
    assert_eq!(schema, CHT_LOWERING_SCHEMA);
    assert_eq!(lifted, raw_json);

    // Editing `:k_w_m_k 200` -> `:k_w_m_k 2` in a legacy file MUST refuse naming `material` and both values!
    let legacy_edited = legacy_ok.replacen(":k_w_m_k 200", ":k_w_m_k 2", 1);
    let err = lift_fsim_to_json(&legacy_edited).expect_err("edited legacy clause must refuse");
    assert_eq!(err.code, "lifting-clause-payload-mismatch");
    assert!(err.message.contains("material"), "{}", err.message);
    assert!(err.message.contains("200") && err.message.contains(":k_w_m_k 2"), "{}", err.message);

    // Wrong SI unit on payload-free .fsim (`:lx 0.01W` instead of `m`) refuses fail-closed.
    let fresh = lower_cooling_cht_json_to_fsim(raw_json).expect("lower");
    let bad_unit = fresh.replacen(":lx 0.01m", ":lx 0.01W", 1);
    let err_unit = lift_fsim_to_json(&bad_unit).expect_err("wrong unit must refuse");
    assert_eq!(err_unit.code, "lifting-wrong-unit");

    // Unknown top-level clause refuses fail-closed instead of silently dropping.
    let bad_clause = format!(
        "{}  (mystery-clause :x 1)\n)\n",
        fresh
            .strip_suffix(")\n")
            .expect("lowered fsim ends with closing paren")
    );
    let err_unk = lift_fsim_to_json(&bad_clause).expect_err("unknown clause must refuse");
    assert_eq!(err_unk.code, "lifting-unknown-clause");
}

fn replace_first_numeric_after_tag(line: &str, tag: &str, unit_suffix: &str, delta_or_scale: impl Fn(f64) -> f64) -> Option<(String, String, String)> {
    let start = line.find(tag)? + tag.len();
    let rest = &line[start..];
    let end = rest
        .find(|c: char| c.is_whitespace() || c == ')')
        .unwrap_or(rest.len());
    let old_tok = &rest[..end];
    let num_str = old_tok.strip_suffix(unit_suffix)?;
    let old_val: f64 = num_str.parse().ok()?;
    let new_val = delta_or_scale(old_val);
    let new_tok = format!("{new_val}{unit_suffix}");
    if new_tok == old_tok {
        return None;
    }
    let mut new_line = String::with_capacity(line.len() + 16);
    new_line.push_str(&line[..start]);
    new_line.push_str(&new_tok);
    new_line.push_str(&rest[end..]);
    Some((old_tok.to_string(), new_tok, new_line))
}

fn replace_first_quoted_after_tag(line: &str, tag: &str, mutate: impl Fn(&str) -> String) -> Option<(String, String, String)> {
    let start = line.find(tag)? + tag.len();
    let rest = &line[start..];
    if !rest.starts_with('"') {
        return None;
    }
    let inner = &rest[1..];
    let close = inner.find('"')?;
    let old_str = &inner[..close];
    let new_str = mutate(old_str);
    if new_str == old_str {
        return None;
    }
    let mut new_line = String::with_capacity(line.len() + 16);
    new_line.push_str(&line[..start + 1]);
    new_line.push_str(&new_str);
    new_line.push_str(&inner[close..]);
    Some((format!("\"{old_str}\""), format!("\"{new_str}\""), new_line))
}

#[test]
fn per_clause_type_mutation_sweep_across_all_cooling_cht_and_kitchen_fixtures() {
    let root = repo_root();
    let mut mutated_cht_clauses = 0usize;
    let mut mutated_kitchen_clauses = 0usize;

    // 1. Every scene in examples/cooling-cht/*.json: mutate one value per clause type.
    let mut cht_paths: Vec<PathBuf> = std::fs::read_dir(root.join("examples/cooling-cht"))
        .expect("read cooling-cht")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    cht_paths.sort();

    for path in &cht_paths {
        let scene_name = path.file_name().unwrap().to_string_lossy();
        let raw = std::fs::read_to_string(path).expect("read json");
        let orig_val = MiniJson::parse(&raw);
        let fsim = lower_cooling_cht_json_to_fsim(&raw).expect("lower cht");
        let lines: Vec<&str> = fsim.lines().collect();

        let clause_specs: &[(&str, &str)] = &[
            ("domain", "  (domain "),
            ("grid-domain", "  (grid-domain "),
            ("material", "  (material "),
            ("part", "  (part "),
            ("component", "  (component "),
            ("heat-source", "  (heat-source "),
            ("boundary", "  (boundary "),
        ];

        for &(clause, prefix) in clause_specs {
            let Some((line_idx, line)) = lines
                .iter()
                .enumerate()
                .find(|(_, l)| l.starts_with(prefix))
            else {
                continue;
            };
            let mutated = match clause {
                "domain" => replace_first_numeric_after_tag(line, ":lx ", "m", |v| v * 1.25),
                "grid-domain" => replace_first_numeric_after_tag(line, ":to ", "m", |v| v * 1.25),
                "material" => replace_first_numeric_after_tag(line, ":k_w_m_k ", "", |v| v * 0.5),
                "part" | "component" => replace_first_quoted_after_tag(line, ":material ", |s| format!("{s}_mut")),
                "heat-source" => replace_first_numeric_after_tag(line, ":power ", "W", |v| v + 1.5),
                "boundary" => replace_first_quoted_after_tag(line, ":kind ", |s| {
                    if s == "wall" { "opening".to_string() } else { "wall".to_string() }
                }),
                _ => None,
            };
            let Some((old_tok, new_tok, new_line)) = mutated else {
                continue;
            };
            let mut edited_lines: Vec<String> = lines.iter().map(|s| (*s).to_string()).collect();
            edited_lines[line_idx] = new_line;
            let edited_fsim = format!("{}\n", edited_lines.join("\n"));
            let (schema, lifted_json) = lift_fsim_to_json(&edited_fsim).unwrap_or_else(|e| {
                panic!("lifting mutated {scene_name} clause={clause} failed: {e}")
            });
            assert_eq!(schema, CHT_LOWERING_SCHEMA);
            let lifted_val = MiniJson::parse(&lifted_json);
            assert!(
                !orig_val.semantic_eq(&lifted_val),
                "mutating {scene_name} clause={clause} ({old_tok} -> {new_tok}) MUST change lifted JSON"
            );
            // Re-lowering the lifted JSON and lifting again must be an exact fixed point!
            let relowered = lower_cooling_cht_json_to_fsim(&lifted_json).expect("relower");
            let (_, relifted) = lift_fsim_to_json(&relowered).expect("relift");
            assert!(
                lifted_val.semantic_eq(&MiniJson::parse(&relifted)),
                "re-lowered mutated {scene_name} clause={clause} did not preserve edited JSON"
            );
            eprintln!(
                "scene={scene_name} clause={clause} old={old_tok} new={new_tok} result=changed-and-roundtripped"
            );
            mutated_cht_clauses += 1;
        }
    }
    assert!(
        mutated_cht_clauses >= 30,
        "expected >= 30 mutated cooling-cht clause checks across all scenes, got {mutated_cht_clauses}"
    );

    // 2. Every fixture in crates/fs-cli/tests/kitchen_wasm_parity/*.request.json: mutate one value per clause type.
    let mut kitchen_paths: Vec<PathBuf> =
        std::fs::read_dir(root.join("crates/fs-cli/tests/kitchen_wasm_parity"))
            .expect("read kitchen_wasm_parity")
            .map(|e| e.expect("entry").path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.ends_with(".request.json"))
            })
            .collect();
    kitchen_paths.sort();

    for path in &kitchen_paths {
        let scene_name = path.file_name().unwrap().to_string_lossy();
        let raw = std::fs::read_to_string(path).expect("read kitchen json");
        let orig_val = MiniJson::parse(&raw);
        let fsim = lower_kitchen_run_json_to_fsim(&raw).expect("lower kitchen");
        let lines: Vec<&str> = fsim.lines().collect();

        let clause_specs: &[(&str, &str)] = &[
            ("room", "  (room "),
            ("fixture", "  (fixture "),
            ("electrical-circuit", "  (electrical-circuit "),
            ("exhaust-hood", "  (exhaust-hood "),
        ];

        for &(clause, prefix) in clause_specs {
            let Some((line_idx, line)) = lines
                .iter()
                .enumerate()
                .find(|(_, l)| l.starts_with(prefix))
            else {
                continue;
            };
            let mutated = match clause {
                "room" => replace_first_numeric_after_tag(line, ":width ", "m", |v| v + 1.5),
                "fixture" | "exhaust-hood" => {
                    replace_first_quoted_after_tag(line, ":id ", |s| format!("{s}_mut"))
                }
                "electrical-circuit" => {
                    replace_first_numeric_after_tag(line, ":breaker ", "A", |v| v + 10.0)
                }
                _ => None,
            };
            let Some((old_tok, new_tok, new_line)) = mutated else {
                continue;
            };
            let mut edited_lines: Vec<String> = lines.iter().map(|s| (*s).to_string()).collect();
            edited_lines[line_idx] = new_line;
            let edited_fsim = format!("{}\n", edited_lines.join("\n"));
            let (schema, lifted_json) = lift_fsim_to_json(&edited_fsim).unwrap_or_else(|e| {
                panic!("lifting mutated {scene_name} clause={clause} failed: {e}")
            });
            assert_eq!(schema, KITCHEN_LOWERING_SCHEMA);
            let lifted_val = MiniJson::parse(&lifted_json);
            assert!(
                !orig_val.semantic_eq(&lifted_val),
                "mutating {scene_name} clause={clause} ({old_tok} -> {new_tok}) MUST change lifted JSON"
            );
            let relowered = lower_kitchen_run_json_to_fsim(&lifted_json).expect("relower");
            let (_, relifted) = lift_fsim_to_json(&relowered).expect("relift");
            assert!(
                lifted_val.semantic_eq(&MiniJson::parse(&relifted)),
                "re-lowered mutated {scene_name} clause={clause} did not preserve edited JSON"
            );
            eprintln!(
                "scene={scene_name} clause={clause} old={old_tok} new={new_tok} result=changed-and-roundtripped"
            );
            mutated_kitchen_clauses += 1;
        }
    }
    assert!(
        mutated_kitchen_clauses >= 40,
        "expected >= 40 mutated kitchen clause checks across all fixtures, got {mutated_kitchen_clauses}"
    );

    // 3. Cross-schema refusal: passing a cooling-cht .fsim to kitchen-run refuses fail-closed.
    let dir = temp_dir("wrong_schema");
    let cht_raw = std::fs::read_to_string(root.join("examples/cooling-cht/compact-board.json"))
        .expect("read compact-board");
    let cht_fsim = lower_cooling_cht_json_to_fsim(&cht_raw).expect("lower cht");
    let cht_path = dir.join("wrong.fsim");
    std::fs::write(&cht_path, &cht_fsim).expect("write wrong.fsim");
    let wrong = fs_cli::run([
        "--json".into(),
        "kitchen-run".into(),
        cht_path.to_string_lossy().into_owned(),
        dir.join("out-wrong").to_string_lossy().into_owned(),
    ]);
    assert_eq!(wrong.exit_code, exit::REFUSED);
    assert!(
        wrong.stderr.contains("kitchen-run-fsim-schema"),
        "stderr={}",
        wrong.stderr
    );
}
