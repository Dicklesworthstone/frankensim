//! Browser guards for the kitchen files that `apps/kitchen-lab/engine-run` compiles unchanged
//! (beads `frankensim-jm0o9.2.3` and `frankensim-jm0o9.2.4`).
//!
//! engine-run includes fs-cli source files with `#[path]`, so a native edit can break the browser
//! build, or make the browser's report differ from the native one, while every native build stays
//! green. These tests read engine-run's manifest, its `lib.rs` and the included files as text and
//! check them natively, outside `#[cfg(test)]` (engine-run builds its library with `test = false`):
//!
//! - every `fs_*` crate an included file names is an engine-run dependency, and fs-lbm (which reads
//!   the clock, spawns threads and sizes pools) is neither named nor a dependency;
//! - every `crate::` path an included file names resolves to a module or item at engine-run's root,
//!   and every `crate::kitchen_*` module is itself included;
//! - no included file reads a clock, builds a clock-reading cancel gate, touches threads or asks for
//!   the core count, or switches on a feature or target `cfg`;
//! - calls of std transcendentals (`exp`, `ln`, `powf`, `powi`, `cbrt` and the rest) match an
//!   allowlist that only shrinks: a site moved to `fs_math::det` lowers its count, and a new site
//!   fails until it calls `fs_math::det`.
//!
//! Comments, string literals and char literals are blanked before any scan, so a doc comment that
//! mentions `Instant::now` does not count. Each test logs one line per included file.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// engine-run, relative to the repository root.
const ENGINE_RUN: &str = "apps/kitchen-lab/engine-run";

/// Std float functions whose results can differ between targets or libm builds.
const TRANSCENDENTALS: [&str; 25] = [
    "exp", "exp2", "exp_m1", "ln", "ln_1p", "log2", "log10", "powf", "powi", "sin", "cos", "tan",
    "sin_cos", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "cbrt", "hypot",
];

/// Std transcendental calls outside `#[cfg(test)]`, per included file, when this test landed.
///
/// `fs_math::det` has `exp`, `ln` and `powi`; it has no `cbrt` or `powf` yet. Lower a count when a
/// site moves to `fs_math::det`; never raise one.
const ALLOWLIST: [(&str, &str, usize); 10] = [
    ("kitchen_appliance.rs", "exp", 3),
    ("kitchen_appliance.rs", "powi", 13),
    ("kitchen_cold.rs", "powi", 1),
    ("kitchen_cook_yield.rs", "ln", 1),
    ("kitchen_cooling.rs", "cbrt", 1),
    ("kitchen_cooling.rs", "powi", 10),
    ("kitchen_delivery.rs", "exp", 1),
    ("kitchen_delivery.rs", "powi", 3),
    ("kitchen_food.rs", "exp", 1),
    ("kitchen_food.rs", "powf", 3),
];

/// One `#[path]`-included file.
struct Included {
    /// The module name engine-run gives it.
    module: String,
    /// Its path relative to the repository root.
    rel: String,
    /// Its file name.
    name: String,
    /// Its source text.
    source: String,
    /// Its source with comments, literals and `#[cfg(test)]` items blanked, offset for offset.
    code: String,
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80
}

fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn repo_root() -> PathBuf {
    normalize(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn blank(out: &mut [u8], from: usize, to: usize) {
    let end = to.min(out.len());
    for c in &mut out[from..end] {
        if *c != b'\n' {
            *c = b' ';
        }
    }
}

/// Whether the `r` at `i` opens a raw string (`r"`, `r#"`, `br"`, `cr#"` ...).
fn raw_string_start(b: &[u8], i: usize) -> bool {
    let prefix_ok = i == 0
        || !is_ident(b[i - 1])
        || ((b[i - 1] == b'b' || b[i - 1] == b'c') && (i < 2 || !is_ident(b[i - 2])));
    if !prefix_ok {
        return false;
    }
    let mut j = i + 1;
    while j < b.len() && b[j] == b'#' {
        j += 1;
    }
    j < b.len() && b[j] == b'"'
}

/// The closing quote of the char literal whose opening quote is at `i`, or `None` for a lifetime
/// or a label.
fn char_literal_end(b: &[u8], i: usize) -> Option<usize> {
    let n = b.len();
    if i + 1 >= n {
        return None;
    }
    if b[i + 1] == b'\\' {
        let mut j = i + 3;
        while j < n && b[j] != b'\'' {
            if b[j] == b'\n' {
                return None;
            }
            j += 1;
        }
        return (j < n).then_some(j);
    }
    let lead = b[i + 1];
    let len = match lead {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        _ => 4,
    };
    let close = i + 1 + len;
    (close < n && b[close] == b'\'' && lead != b'\n' && lead != b'\'').then_some(close)
}

/// `src` with every comment and every string, raw string and char literal blanked to spaces, byte
/// for byte with newlines kept, so offsets and line numbers still match `src`.
fn strip(src: &str) -> String {
    let b = src.as_bytes();
    let n = b.len();
    let mut out = b.to_vec();
    let mut i = 0;
    while i < n {
        let c = b[i];
        if c == b'/' && i + 1 < n && b[i + 1] == b'/' {
            let end = src[i..].find('\n').map_or(n, |k| i + k);
            blank(&mut out, i, end);
            i = end;
        } else if c == b'/' && i + 1 < n && b[i + 1] == b'*' {
            let mut depth = 0usize;
            let mut j = i;
            while j < n {
                if b[j] == b'/' && j + 1 < n && b[j + 1] == b'*' {
                    depth += 1;
                    j += 2;
                } else if b[j] == b'*' && j + 1 < n && b[j + 1] == b'/' {
                    depth -= 1;
                    j += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            blank(&mut out, i, j);
            i = j;
        } else if c == b'r' && raw_string_start(b, i) {
            let mut j = i + 1;
            while b[j] == b'#' {
                j += 1;
            }
            let hashes = j - i - 1;
            let body = j + 1;
            let mut k = body;
            let end = loop {
                if k >= n {
                    break n;
                }
                if b[k] == b'"'
                    && k + 1 + hashes <= n
                    && b[k + 1..k + 1 + hashes].iter().all(|&h| h == b'#')
                {
                    break k;
                }
                k += 1;
            };
            blank(&mut out, body, end);
            i = end + 1 + hashes;
        } else if c == b'"' {
            let mut j = i + 1;
            while j < n && b[j] != b'"' {
                if b[j] == b'\\' {
                    j += 1;
                }
                j += 1;
            }
            blank(&mut out, i + 1, j);
            i = j + 1;
        } else if c == b'\'' {
            if let Some(end) = char_literal_end(b, i) {
                blank(&mut out, i + 1, end);
                i = end + 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    String::from_utf8(out).expect("blanking ASCII delimiters keeps UTF-8")
}

/// The index of the `close` that matches the `open` at `open_at` (the last index if none does).
fn matching(b: &[u8], open_at: usize, open: u8, close: u8) -> usize {
    let mut depth = 0usize;
    for (j, &c) in b.iter().enumerate().skip(open_at) {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return j;
            }
        }
    }
    b.len().saturating_sub(1)
}

/// `code` (already stripped) with every item under `#[cfg(test)]` blanked.
fn blank_cfg_test(code: &str) -> String {
    const ATTR: &str = "#[cfg(test)]";
    let b = code.as_bytes();
    let n = b.len();
    let mut out = b.to_vec();
    let mut covered_until = 0;
    let mut at = 0;
    while let Some(k) = code[at..].find(ATTR) {
        let start = at + k;
        at = start + ATTR.len();
        if start < covered_until {
            continue;
        }
        let mut j = start + ATTR.len();
        loop {
            while j < n && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j + 1 < n && b[j] == b'#' && b[j + 1] == b'[' {
                j = matching(b, j + 1, b'[', b']') + 1;
            } else {
                break;
            }
        }
        let mut depth = 0i64;
        let end = loop {
            if j >= n {
                break n;
            }
            match b[j] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b';' if depth == 0 => break j + 1,
                b'{' if depth == 0 => break matching(b, j, b'{', b'}') + 1,
                _ => {}
            }
            j += 1;
        };
        blank(&mut out, start, end);
        covered_until = end;
    }
    String::from_utf8(out).expect("blanking keeps UTF-8")
}

/// The 1-based line of byte offset `off`, which always starts a token or an ASCII delimiter.
fn line_of(code: &str, off: usize) -> usize {
    code[..off].matches('\n').count() + 1
}

fn source_line(source: &str, line: usize) -> &str {
    source.lines().nth(line - 1).unwrap_or("").trim()
}

fn next_non_space(b: &[u8], from: usize) -> Option<usize> {
    (from..b.len()).find(|&k| !b[k].is_ascii_whitespace())
}

fn prev_non_space(b: &[u8], before: usize) -> Option<usize> {
    (0..before).rev().find(|&k| !b[k].is_ascii_whitespace())
}

/// Every identifier in `code` with its byte offset.
fn idents(code: &str) -> Vec<(usize, &str)> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if is_ident(b[i]) && (i == 0 || !is_ident(b[i - 1])) {
            let s = i;
            while i < b.len() && is_ident(b[i]) {
                i += 1;
            }
            if !b[s].is_ascii_digit() {
                out.push((s, &code[s..i]));
            }
        } else {
            i += 1;
        }
    }
    out
}

/// The leading identifier of `text` after leading whitespace.
fn leading_ident(text: &str) -> String {
    text.trim_start()
        .bytes()
        .take_while(|&c| is_ident(c))
        .map(char::from)
        .collect()
}

/// The `fs_*` crates `code` names: each path head `fs_x::` that does not follow `name::`, and each
/// `use fs_x;` or `use fs_x as y;`.
fn fs_crates(code: &str) -> Vec<(usize, String)> {
    let b = code.as_bytes();
    let toks = idents(code);
    let mut out = Vec::new();
    for (t, &(s, w)) in toks.iter().enumerate() {
        if !w.starts_with("fs_") {
            continue;
        }
        let next = next_non_space(b, s + w.len());
        let after_path = s >= 3 && &b[s - 2..s] == b"::" && is_ident(b[s - 3]);
        let path_head = next.is_some_and(|k| b[k..].starts_with(b"::")) && !after_path;
        let use_alone = t > 0
            && toks[t - 1].1 == "use"
            && next.is_some_and(|k| b[k] == b';' || b[k..].starts_with(b"as "));
        if path_head || use_alone {
            out.push((s, w.to_owned()));
        }
    }
    out
}

/// The names `code` reaches through `crate::`: `crate::x::...` gives `x`, and
/// `crate::{a, b::c}` gives `a` and `b`.
fn crate_refs(code: &str) -> Vec<(usize, String)> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    for &(s, w) in &idents(code) {
        if w != "crate" || (s > 0 && (b[s - 1] == b'$' || b[s - 1] == b':')) {
            continue;
        }
        let Some(k) = next_non_space(b, s + w.len()) else {
            continue;
        };
        if !b[k..].starts_with(b"::") {
            continue;
        }
        let Some(h) = next_non_space(b, k + 2) else {
            continue;
        };
        if b[h] == b'{' {
            let close = matching(b, h, b'{', b'}');
            let mut depth = 0usize;
            let mut part_start = h + 1;
            for j in h + 1..=close {
                match b[j] {
                    b'{' => depth += 1,
                    b'}' if depth > 0 => depth -= 1,
                    b',' | b'}' if depth == 0 => {
                        let name = leading_ident(&code[part_start..j]);
                        if !name.is_empty() && name != "self" {
                            out.push((part_start, name));
                        }
                        part_start = j + 1;
                    }
                    _ => {}
                }
            }
        } else {
            let name = leading_ident(&code[h..]);
            if !name.is_empty() {
                out.push((h, name));
            }
        }
    }
    out
}

/// The names declared or imported at the root of engine-run's `lib.rs` (stripped).
fn root_names(code: &str) -> BTreeSet<String> {
    let b = code.as_bytes();
    let toks = idents(code);
    let mut names = BTreeSet::new();
    let mut depth = 0i64;
    let mut p = 0;
    let mut t = 0;
    while t < toks.len() {
        let (s, w) = toks[t];
        for &c in &b[p..s] {
            if c == b'{' {
                depth += 1;
            } else if c == b'}' {
                depth -= 1;
            }
        }
        p = s;
        if depth == 0 {
            match w {
                "mod" | "fn" | "struct" | "enum" | "const" | "static" | "type" | "trait"
                | "union" | "macro_rules" => {
                    if let Some(&(_, name)) = toks.get(t + 1) {
                        names.insert(name.to_owned());
                    }
                }
                "use" => {
                    let end = code[s..].find(';').map_or(code.len(), |k| s + k);
                    while t + 1 < toks.len() && toks[t + 1].0 < end {
                        t += 1;
                        names.insert(toks[t].1.to_owned());
                    }
                    p = end;
                }
                _ => {}
            }
        }
        t += 1;
    }
    names
}

/// Clock reads, clock-reading cancel gates, thread use, core-count queries and feature or target
/// `cfg`s in `code`, each with its offset and the reason.
fn forbidden(code: &str) -> Vec<(usize, String)> {
    const NEEDLES: [(&str, &str); 6] = [
        ("Instant::now", "reads the clock"),
        ("SystemTime::now", "reads the clock"),
        (
            "CancelGate::new(",
            "reads the clock; use CancelGate::new_clock_free",
        ),
        (
            "CancelGate::default(",
            "reads the clock; use CancelGate::new_clock_free",
        ),
        ("thread::", "touches threads"),
        ("available_parallelism", "asks for the core count"),
    ];
    let b = code.as_bytes();
    let mut out = Vec::new();
    for (needle, why) in NEEDLES {
        let mut at = 0;
        while let Some(k) = code[at..].find(needle) {
            let s = at + k;
            if s == 0 || !is_ident(b[s - 1]) {
                out.push((s, format!("`{}` {why}", needle.trim_end_matches('('))));
            }
            at = s + needle.len();
        }
    }
    for &(s, w) in &idents(code) {
        if w != "cfg" && w != "cfg_attr" {
            continue;
        }
        let mut k = s + w.len();
        if b.get(k) == Some(&b'!') {
            k += 1;
        }
        let Some(open) = next_non_space(b, k) else {
            continue;
        };
        if b[open] != b'(' {
            continue;
        }
        let close = matching(b, open, b'(', b')');
        let inner = &code[open + 1..close];
        if idents(inner)
            .iter()
            .any(|&(_, x)| x == "feature" || x.starts_with("target"))
        {
            let shown: Vec<&str> = code[s..=close].split_whitespace().collect();
            out.push((
                s,
                format!("`{}` switches on a feature or target", shown.join(" ")),
            ));
        }
    }
    out
}

/// Std transcendental calls in `code`: `x.exp()` and `f64::exp(x)` count; `det::exp(x)` does not.
fn transcendental_counts(code: &str) -> BTreeMap<&'static str, usize> {
    let b = code.as_bytes();
    let mut counts = BTreeMap::new();
    for &(s, w) in &idents(code) {
        let Some(&name) = TRANSCENDENTALS.iter().find(|&&f| f == w) else {
            continue;
        };
        let call = next_non_space(b, s + w.len()).is_some_and(|k| b[k] == b'(');
        let method = prev_non_space(b, s).is_some_and(|k| b[k] == b'.');
        let ufcs = s >= 5 && (&b[s - 5..s] == b"f64::" || &b[s - 5..s] == b"f32::");
        if call && (method || ufcs) {
            *counts.entry(name).or_insert(0) += 1;
        }
    }
    counts
}

/// The files engine-run's `lib.rs` includes with `#[path]`, in order.
fn included() -> Vec<Included> {
    let root = repo_root();
    let lib_path = root.join(ENGINE_RUN).join("src/lib.rs");
    let lib_src = read(&lib_path);
    let lib_code = strip(&lib_src);
    let src_dir = lib_path
        .parent()
        .expect("lib.rs has a directory")
        .to_path_buf();
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(k) = lib_code[at..].find("#[path") {
        let start = at + k;
        let q1 = start
            + lib_src[start..]
                .find('"')
                .expect("a #[path] attribute has a string");
        let q2 = q1
            + 1
            + lib_src[q1 + 1..]
                .find('"')
                .expect("the #[path] string closes");
        let close = q2
            + lib_code[q2..]
                .find(']')
                .expect("the #[path] attribute closes");
        let after = lib_code[close + 1..].trim_start();
        let after = after.strip_prefix("pub ").map_or(after, str::trim_start);
        let decl = after
            .strip_prefix("mod ")
            .expect("a #[path] attribute precedes `mod name;`");
        let module = leading_ident(decl);
        let file = normalize(&src_dir.join(&lib_src[q1 + 1..q2]));
        let rel = file
            .strip_prefix(&root)
            .expect("inside the repository")
            .display()
            .to_string();
        let name = file
            .file_name()
            .expect("a file")
            .to_string_lossy()
            .into_owned();
        let source = read(&file);
        let code = blank_cfg_test(&strip(&source));
        out.push(Included {
            module,
            rel,
            name,
            source,
            code,
        });
        at = close + 1;
    }
    assert!(
        !out.is_empty(),
        "engine-run's lib.rs includes no file with #[path]"
    );
    println!("case=kitchen-browser-guards included={}", out.len());
    out
}

/// engine-run's dependencies (normal and per-target), with `-` read as `_`.
fn engine_run_dependencies() -> BTreeSet<String> {
    let manifest = read(&repo_root().join(ENGINE_RUN).join("Cargo.toml"));
    let mut deps = BTreeSet::new();
    let mut in_deps = false;
    for raw in manifest.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.starts_with('[') {
            let section = line.trim_matches(|c| c == '[' || c == ']');
            in_deps = section == "dependencies"
                || (section.starts_with("target.") && section.ends_with(".dependencies"));
            if let Some(name) = section.strip_prefix("dependencies.") {
                deps.insert(name.replace('-', "_"));
            }
            continue;
        }
        if in_deps && let Some((name, _)) = line.split_once('=') {
            let name = name.trim();
            if !name.is_empty() {
                deps.insert(name.replace('-', "_"));
            }
        }
    }
    deps
}

#[test]
fn the_scanner_skips_comments_literals_and_test_items_and_finds_the_rest() {
    let src = r##"
// Instant::now() in a line comment
/* nested /* Instant::now() */ std::thread::spawn */
const S: &str = "Instant::now() { in a string";
const R: &str = r#"std::thread::spawn " { in a raw string"#;
const C: char = '{';
const Q: u8 = b'"';
fn lag<'a>(x: &'a f64) -> f64 { x.exp() + f64::powi(*x, 2) + fs_math::det::exp(*x) }
fn clock() -> u64 { Instant::now().elapsed().as_secs() }
fn gate() { let _ = CancelGate::new_clock_free(); }
#[cfg(feature = "fast")]
fn fast() {}
#[cfg(test)]
mod tests {
    fn t() { let _ = std::time::Instant::now(); let _ = 1.0f64.ln(); std::thread::spawn(|| {}); }
}
use fs_airflow::hood_plume::x;
fn f() { crate::kitchen_ops::run(); }
use crate::{CommandOutput, kitchen_run::{a, b}};
"##;
    let code = blank_cfg_test(&strip(src));
    assert_eq!(code.len(), src.len(), "blanking keeps every offset");
    let line_starting = |p: &str| src.lines().position(|l| l.starts_with(p)).expect("line") + 1;
    let found: Vec<(usize, String)> = forbidden(&code)
        .into_iter()
        .map(|(off, why)| (line_of(&code, off), why))
        .collect();
    println!("case=kitchen-browser-guards check=scanner-self-test forbidden={found:?}");
    assert_eq!(
        found.len(),
        2,
        "only the clock read and the feature cfg: {found:?}"
    );
    assert_eq!(found[0].0, line_starting("fn clock"));
    assert_eq!(found[1].0, line_starting("#[cfg(feature"));
    let counts = transcendental_counts(&code);
    assert_eq!(
        counts.get("exp"),
        Some(&1),
        "x.exp() counts, det::exp does not: {counts:?}"
    );
    assert_eq!(counts.get("powi"), Some(&1), "f64::powi counts: {counts:?}");
    assert_eq!(
        counts.get("ln"),
        None,
        "a call inside #[cfg(test)] does not count: {counts:?}"
    );
    let crates: Vec<String> = fs_crates(&code).into_iter().map(|(_, c)| c).collect();
    assert_eq!(crates, ["fs_math", "fs_airflow"]);
    let refs: Vec<String> = crate_refs(&code).into_iter().map(|(_, c)| c).collect();
    assert_eq!(refs, ["kitchen_ops", "CommandOutput", "kitchen_run"]);
}

#[test]
fn engine_run_depends_on_every_fs_crate_the_included_files_name() {
    let files = included();
    let deps = engine_run_dependencies();
    let mut missing = Vec::new();
    let mut named = BTreeSet::new();
    for f in &files {
        let mut crates = BTreeSet::new();
        for (off, krate) in fs_crates(&f.code) {
            if !deps.contains(&krate) {
                let line = line_of(&f.code, off);
                missing.push(format!(
                    "{}:{line}: `{krate}` is not an engine-run dependency: {}",
                    f.rel,
                    source_line(&f.source, line)
                ));
            }
            crates.insert(krate);
        }
        println!(
            "case=kitchen-browser-guards check=fs-crates file={} crates={}",
            f.rel,
            crates.iter().cloned().collect::<Vec<_>>().join(",")
        );
        named.extend(crates);
    }
    let unnamed: Vec<&String> = deps
        .iter()
        .filter(|d| d.starts_with("fs_") && !named.contains(*d))
        .collect();
    println!(
        "case=kitchen-browser-guards check=fs-crates named={} engine_run_fs_deps={} \
         deps_no_included_file_names={unnamed:?}",
        named.len(),
        deps.iter().filter(|d| d.starts_with("fs_")).count()
    );
    assert!(
        missing.is_empty(),
        "add these crates to {ENGINE_RUN}/Cargo.toml with fs-cli's features, or the browser build \
         breaks:\n{}",
        missing.join("\n")
    );
    assert!(
        !named.contains("fs_lbm") && !deps.contains("fs_lbm"),
        "fs-lbm reads the clock, spawns threads and sizes pools: keep it out of the browser"
    );
}

#[test]
fn every_crate_path_in_the_included_files_resolves_in_engine_run() {
    let lib_code = blank_cfg_test(&strip(&read(
        &repo_root().join(ENGINE_RUN).join("src/lib.rs"),
    )));
    let roots = root_names(&lib_code);
    let files = included();
    let modules: BTreeSet<&str> = files.iter().map(|f| f.module.as_str()).collect();
    let mut problems = Vec::new();
    for f in &files {
        let refs = crate_refs(&f.code);
        let mut names = BTreeSet::new();
        for (off, name) in refs {
            let line = line_of(&f.code, off);
            if name.starts_with("kitchen_") && !modules.contains(name.as_str()) {
                problems.push(format!(
                    "{}:{line}: `crate::{name}` is not #[path]-included by engine-run: {}",
                    f.rel,
                    source_line(&f.source, line)
                ));
            } else if !roots.contains(&name) {
                problems.push(format!(
                    "{}:{line}: `crate::{name}` is not at engine-run's root: {}",
                    f.rel,
                    source_line(&f.source, line)
                ));
            }
            names.insert(name);
        }
        println!(
            "case=kitchen-browser-guards check=crate-paths file={} module={} names={}",
            f.rel,
            f.module,
            names.into_iter().collect::<Vec<_>>().join(",")
        );
    }
    assert!(
        problems.is_empty(),
        "include the module in {ENGINE_RUN}/src/lib.rs, or import the item at its root:\n{}",
        problems.join("\n")
    );
}

#[test]
fn included_files_read_no_clock_touch_no_thread_and_switch_on_no_feature_or_target() {
    let files = included();
    let mut problems = Vec::new();
    for f in &files {
        let hits = forbidden(&f.code);
        println!(
            "case=kitchen-browser-guards check=determinism file={} violations={}",
            f.rel,
            hits.len()
        );
        for (off, why) in hits {
            let line = line_of(&f.code, off);
            problems.push(format!(
                "{}:{line}: {why}: {}",
                f.rel,
                source_line(&f.source, line)
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "the browser build runs these files on one thread with no clock and no cfg switch, so the \
         native and browser reports stay byte-identical:\n{}",
        problems.join("\n")
    );
}

#[test]
fn std_transcendental_sites_match_the_shrinking_allowlist() {
    let files = included();
    let allowed: BTreeMap<(String, String), usize> = ALLOWLIST
        .iter()
        .map(|&(f, n, c)| ((f.to_owned(), n.to_owned()), c))
        .collect();
    let mut measured = BTreeMap::new();
    for f in &files {
        let counts = transcendental_counts(&f.code);
        println!(
            "case=kitchen-browser-guards check=transcendentals file={} counts={counts:?}",
            f.rel
        );
        for (name, c) in counts {
            measured.insert((f.name.clone(), name.to_owned()), c);
        }
    }
    let mut problems = Vec::new();
    let keys: BTreeSet<&(String, String)> = allowed.keys().chain(measured.keys()).collect();
    for key in keys {
        let a = allowed.get(key).copied().unwrap_or(0);
        let m = measured.get(key).copied().unwrap_or(0);
        if m > a {
            problems.push(format!(
                "{} `{}`: {m} calls against an allowlist of {a}: call fs_math::det instead",
                key.0, key.1
            ));
        } else if m < a {
            problems.push(format!(
                "{} `{}`: {m} calls against an allowlist of {a}: lower ALLOWLIST to {m}",
                key.0, key.1
            ));
        }
    }
    let total: usize = measured.values().sum();
    let powi: usize = measured
        .iter()
        .filter(|(k, _)| k.1 == "powi")
        .map(|(_, c)| c)
        .sum();
    println!(
        "case=kitchen-browser-guards check=transcendentals total={total} without_powi={}",
        total - powi
    );
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
