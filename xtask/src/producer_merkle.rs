//! Artifact M5: Transitive Non-Test Producer-AST Merkle Freshness Algebra
//! (beads `frankensim-rc-1109-root-3gc12.28.19` and `.28.24`).
//!
//! Computes a deterministic BLAKE3 Merkle-DAG digest over the non-test producer
//! source closure behind any L3/L4 retained capability receipt:
//!
//!   H_prod(R) = BLAKE3(PRODUCER_MERKLE_DOMAIN || "\n" ||
//!               concat_sorted(rel_path || ":" || BLAKE3(canonical_bytes(path)) || "\n"))
//!
//! For `.rs` source files, `canonical_bytes` runs a deterministic Rust token
//! normalizer that strips:
//!   - line comments (`//...`) and nested block comments (`/* ... */`);
//!   - formatting / whitespace differences (canonical single-space separation);
//!   - `#[cfg(test)]` / `#[cfg(all(..., test, ...))]` annotated items and
//!     their full brace-balanced blocks or semicolon-terminated declarations.
//!
//! Freshness properties:
//!   1. Editing comments, formatting, or `#[cfg(test)]` unit tests produces the
//!      EXACT bit-identical `H_prod` digest (zero false-stale churn).
//!   2. Mutating ANY non-test arithmetic expression, constant, or statement in
//!      ANY declared producer file immediately flips `H_prod` (zero silent staleness).
//!   3. Zero `git` calls: `H_prod` is 100% invariant in git-less DSR source archives.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// BLAKE3 domain tag separating producer-closure Merkle roots from other hashes.
pub const PRODUCER_MERKLE_DOMAIN: &str = "org.frankensim.xtask.producer-merkle.v1";

/// Deterministic producer-closure Merkle digest plus per-file digest map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProducerMerkleReport {
    /// 64-character lowercase hex BLAKE3 Merkle root across all sorted closure files.
    pub root_hex: String,
    /// Total resolved files included in the Merkle root.
    pub file_count: usize,
    /// Sorted map of repository-relative POSIX path -> 64-hex BLAKE3 digest.
    pub file_hashes: BTreeMap<String, String>,
}

/// Canonicalize Rust source bytes by stripping comments, normalizing whitespace,
/// and removing every `#[cfg(test)]` (or `#[cfg(all(..., test, ...))]`) item.
#[must_use]
pub fn strip_nontest_rust_tokens(source: &str) -> Vec<u8> {
    use tok_impl::RustTok as Tok;

    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens: Vec<Tok> = Vec::with_capacity(len / 4);

    while i < len {
        let b = bytes[i];
        // Skip ASCII whitespace.
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `//...`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment `/* ... */`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Raw string literal: `r#"..."#`, `r"..."`, `br#"..."#`, `cr#"..."#`
        if let Some((end_idx, raw_lit)) = scan_raw_string(bytes, i) {
            tokens.push(Tok::Text(raw_lit));
            i = end_idx;
            continue;
        }
        // Normal / byte / c-string literal: `"..."`, `b"..."`, `c"..."`
        if b == b'"'
            || ((b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'"')
        {
            let start = i;
            if b != b'"' {
                i += 1;
            }
            i += 1; // opening quote
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            tokens.push(Tok::Text(source[start..i].to_string()));
            continue;
        }
        // Byte char literal `b'x'` or `b'\n'`
        if b == b'b' && i + 1 < len && bytes[i + 1] == b'\'' {
            let start = i;
            i += 2;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'\'' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            tokens.push(Tok::Text(source[start..i].to_string()));
            continue;
        }
        // Char literal vs lifetime (`'a` vs `'a'` or `'\''`)
        if b == b'\'' {
            if let Some(end_idx) = scan_char_literal(bytes, i) {
                tokens.push(Tok::Text(source[i..end_idx].to_string()));
                i = end_idx;
                continue;
            }
            // Lifetime `'ident`
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(Tok::Text(source[start..i].to_string()));
            continue;
        }
        // Structural single-byte delimiters.
        match b {
            b'#' => {
                tokens.push(Tok::Hash);
                i += 1;
                continue;
            }
            b'!' => {
                tokens.push(Tok::Bang);
                i += 1;
                continue;
            }
            b'[' => {
                tokens.push(Tok::LBracket);
                i += 1;
                continue;
            }
            b']' => {
                tokens.push(Tok::RBracket);
                i += 1;
                continue;
            }
            b'(' => {
                tokens.push(Tok::LParen);
                i += 1;
                continue;
            }
            b')' => {
                tokens.push(Tok::RParen);
                i += 1;
                continue;
            }
            b'{' => {
                tokens.push(Tok::LBrace);
                i += 1;
                continue;
            }
            b'}' => {
                tokens.push(Tok::RBrace);
                i += 1;
                continue;
            }
            b';' => {
                tokens.push(Tok::Semi);
                i += 1;
                continue;
            }
            _ => {}
        }
        // Identifier or number token.
        if b.is_ascii_alphanumeric() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(Tok::Text(source[start..i].to_string()));
            continue;
        }
        // Other punctuation byte (operators like +, -, *, /, =, :, ., <, >, etc.).
        let ch = source[i..].chars().next().unwrap_or(' ');
        let next = i + ch.len_utf8();
        tokens.push(Tok::Text(source[i..next].to_string()));
        i = next;
    }

    // Filter out `#[cfg(test)]` items (outer attributes only; ignore `#![...]`).
    let mut out = String::with_capacity(source.len() / 2);
    let mut idx = 0usize;
    let n = tokens.len();
    let mut first = true;

    let push_tok = |out: &mut String, first: &mut bool, tok: &Tok| {
        if !*first {
            out.push(' ');
        }
        *first = false;
        match tok {
            Tok::Hash => out.push('#'),
            Tok::Bang => out.push('!'),
            Tok::LBracket => out.push('['),
            Tok::RBracket => out.push(']'),
            Tok::LParen => out.push('('),
            Tok::RParen => out.push(')'),
            Tok::LBrace => out.push('{'),
            Tok::RBrace => out.push('}'),
            Tok::Semi => out.push(';'),
            Tok::Text(s) => out.push_str(s),
        }
    };

    while idx < n {
        if let Some(after_attr) = match_cfg_test_outer_attr(&tokens, idx) {
            // Skip any following outer attributes attached to the same test item.
            let mut cursor = after_attr;
            while let Some(next_after) = skip_outer_attr(&tokens, cursor) {
                cursor = next_after;
            }
            // Skip the annotated item itself until its closing `}` (at brace depth 0)
            // or terminating `;` (at paren/bracket/brace depth 0).
            let mut paren = 0usize;
            let mut bracket = 0usize;
            let mut brace = 0usize;
            let mut saw_brace = false;
            while cursor < n {
                match tokens[cursor] {
                    Tok::LParen => paren += 1,
                    Tok::RParen => paren = paren.saturating_sub(1),
                    Tok::LBracket => bracket += 1,
                    Tok::RBracket => bracket = bracket.saturating_sub(1),
                    Tok::LBrace => {
                        brace += 1;
                        saw_brace = true;
                    }
                    Tok::RBrace => {
                        brace = brace.saturating_sub(1);
                        cursor += 1;
                        if saw_brace && brace == 0 && paren == 0 && bracket == 0 {
                            break;
                        }
                        continue;
                    }
                    Tok::Semi if !saw_brace && paren == 0 && bracket == 0 && brace == 0 => {
                        cursor += 1;
                        break;
                    }
                    _ => {}
                }
                cursor += 1;
            }
            idx = cursor;
            continue;
        }
        push_tok(&mut out, &mut first, &tokens[idx]);
        idx += 1;
    }

    out.into_bytes()
}

fn scan_raw_string(bytes: &[u8], start: usize) -> Option<(usize, String)> {
    let len = bytes.len();
    let mut i = start;
    if bytes[i] == b'b' || bytes[i] == b'c' {
        i += 1;
    }
    if i >= len || bytes[i] != b'r' {
        return None;
    }
    i += 1;
    let mut hashes = 0usize;
    while i < len && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if i >= len || bytes[i] != b'"' {
        return None;
    }
    i += 1; // opening quote
    while i < len {
        if bytes[i] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && i + 1 + matched < len && bytes[i + 1 + matched] == b'#' {
                matched += 1;
            }
            if matched == hashes {
                let end = i + 1 + hashes;
                let s = String::from_utf8_lossy(&bytes[start..end]).into_owned();
                return Some((end, s));
            }
        }
        i += 1;
    }
    None
}

fn scan_char_literal(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    if start + 2 >= len || bytes[start] != b'\'' {
        return None;
    }
    let mut i = start + 1;
    if bytes[i] == b'\\' {
        // Escaped char: `'\n'`, `'\''`, `'\x7f'`, `'\u{1F600}'`
        i += 1;
        while i < len && bytes[i] != b'\'' && bytes[i] != b'\n' {
            if bytes[i] == b'\\' && i + 1 < len {
                i += 2;
            } else {
                i += 1;
            }
            if i - start > 16 {
                return None;
            }
        }
        if i < len && bytes[i] == b'\'' {
            return Some(i + 1);
        }
        return None;
    }
    // Single non-newline UTF-8 scalar followed immediately by `'`.
    let tail = std::str::from_utf8(&bytes[i..]).ok()?;
    let ch = tail.chars().next()?;
    if ch == '\n' || ch == '\'' {
        return None;
    }
    let after_ch = i + ch.len_utf8();
    if after_ch < len && bytes[after_ch] == b'\'' {
        Some(after_ch + 1)
    } else {
        None
    }
}

fn skip_outer_attr<T>(tokens: &[T], start: usize) -> Option<usize>
where
    T: TokenProbe,
{
    if start + 2 >= tokens.len() || !tokens[start].is_hash() || !tokens[start + 1].is_lbracket() {
        return None;
    }
    let mut i = start + 2;
    let mut depth = 1usize;
    while i < tokens.len() && depth > 0 {
        if tokens[i].is_lbracket() {
            depth += 1;
        } else if tokens[i].is_rbracket() {
            depth -= 1;
        }
        i += 1;
    }
    (depth == 0).then_some(i)
}

fn match_cfg_test_outer_attr<T>(tokens: &[T], start: usize) -> Option<usize>
where
    T: TokenProbe,
{
    let end = skip_outer_attr(tokens, start)?;
    // Inner slice inside `#[ ... ]` is `start+2 .. end-1`.
    let inner = &tokens[start + 2..end - 1];
    if inner.len() < 4 {
        return None;
    }
    if inner[0].as_text() != Some("cfg") || !inner[1].is_lparen() || !inner[inner.len() - 1].is_rparen() {
        return None;
    }
    let arg = &inner[2..inner.len() - 1];
    // Exact `#[cfg(test)]`
    if arg.len() == 1 && arg[0].as_text() == Some("test") {
        return Some(end);
    }
    // `#[cfg(all(..., test, ...))]` (conjunction where `test` is a direct argument, not `not(test)`)
    if arg.len() >= 3
        && arg[0].as_text() == Some("all")
        && arg[1].is_lparen()
        && arg[arg.len() - 1].is_rparen()
    {
        let mut depth = 0usize;
        for t in &arg[2..arg.len() - 1] {
            if t.is_lparen() {
                depth += 1;
            } else if t.is_rparen() {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && t.as_text() == Some("test") {
                return Some(end);
            }
        }
    }
    None
}

trait TokenProbe {
    fn is_hash(&self) -> bool;
    fn is_lbracket(&self) -> bool;
    fn is_rbracket(&self) -> bool;
    fn is_lparen(&self) -> bool;
    fn is_rparen(&self) -> bool;
    fn as_text(&self) -> Option<&str>;
}

// Implement TokenProbe cleanly via a small module-private wrapper inside strip_nontest_rust_tokens.
// Since Rust does not allow impl on local enums outside their fn, hoist `RustTok` below.
mod tok_impl {
    use super::TokenProbe;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) enum RustTok {
        Hash,
        Bang,
        LBracket,
        RBracket,
        LParen,
        RParen,
        LBrace,
        RBrace,
        Semi,
        Text(String),
    }

    impl TokenProbe for RustTok {
        fn is_hash(&self) -> bool {
            matches!(self, Self::Hash)
        }
        fn is_lbracket(&self) -> bool {
            matches!(self, Self::LBracket)
        }
        fn is_rbracket(&self) -> bool {
            matches!(self, Self::RBracket)
        }
        fn is_lparen(&self) -> bool {
            matches!(self, Self::LParen)
        }
        fn is_rparen(&self) -> bool {
            matches!(self, Self::RParen)
        }
        fn as_text(&self) -> Option<&str> {
            match self {
                Self::Text(s) => Some(s.as_str()),
                _ => None,
            }
        }
    }
}

fn canonicalize_producer_bytes(rel_posix: &str, raw: Vec<u8>) -> Result<Vec<u8>, String> {
    if rel_posix.ends_with(".rs") {
        let src = std::str::from_utf8(&raw)
            .map_err(|e| format!("producer Rust file {rel_posix:?} is not UTF-8: {e}"))?;
        Ok(strip_nontest_rust_tokens(src))
    } else {
        // Normalize CRLF -> LF for non-Rust scripts/cards/TSVs so cross-OS archives match.
        Ok(raw.into_iter().filter(|&b| b != b'\r').collect())
    }
}

fn finalize_merkle_report(file_hashes: BTreeMap<String, String>) -> Result<ProducerMerkleReport, String> {
    if file_hashes.is_empty() {
        return Err("producer_closure resolved to zero files".into());
    }
    let mut manifest = String::with_capacity(file_hashes.len() * 128 + 64);
    let _ = writeln!(manifest, "{PRODUCER_MERKLE_DOMAIN}");
    for (rel, hex) in &file_hashes {
        let _ = writeln!(manifest, "{rel}:{hex}");
    }
    let root_hex = fs_blake3::hash_bytes(manifest.as_bytes()).to_hex();
    Ok(ProducerMerkleReport {
        root_hex,
        file_count: file_hashes.len(),
        file_hashes,
    })
}

fn validate_closure_rel_path(rel: &str) -> Result<String, String> {
    let trimmed = rel.trim().replace('\\', "/");
    let trimmed = trimmed.trim_end_matches('/').to_string();
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.contains("..") {
        return Err(format!(
            "invalid producer_closure path {rel:?}: must be a clean repo-relative path"
        ));
    }
    Ok(trimmed)
}

fn is_excluded_dir_component(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "target" | "node_modules" | "tests" | "benches")
}

/// Compute the deterministic non-test producer-closure BLAKE3 Merkle root across
/// `closure_paths` relative to `root` (files or directories).
///
/// # Errors
/// Fails closed if `closure_paths` is empty, if any declared path is missing,
/// unreadable, escapes `root`, or resolves to zero files.
pub fn compute_producer_merkle_root(
    root: &Path,
    closure_paths: &[String],
) -> Result<ProducerMerkleReport, String> {
    if closure_paths.is_empty() {
        return Err("producer_closure must list at least one producer file or directory".into());
    }

    let mut resolved_files: Vec<(String, PathBuf)> = Vec::new();
    for rel in closure_paths {
        let trimmed = validate_closure_rel_path(rel)?;
        let full = root.join(&trimmed);
        if !full.exists() {
            return Err(format!(
                "producer_closure path {trimmed:?} does not exist under {}",
                root.display()
            ));
        }
        if full.is_file() {
            resolved_files.push((trimmed, full));
        } else if full.is_dir() {
            let before = resolved_files.len();
            collect_producer_dir_files(root, &full, &mut resolved_files)?;
            if resolved_files.len() == before {
                return Err(format!(
                    "producer_closure directory {trimmed:?} contains zero producer files"
                ));
            }
        } else {
            return Err(format!(
                "producer_closure path {trimmed:?} is neither a regular file nor directory"
            ));
        }
    }

    let mut file_hashes: BTreeMap<String, String> = BTreeMap::new();
    for (rel_posix, abs_path) in resolved_files {
        if file_hashes.contains_key(&rel_posix) {
            continue;
        }
        let raw = std::fs::read(&abs_path)
            .map_err(|e| format!("failed to read producer file {rel_posix:?}: {e}"))?;
        let canonical = canonicalize_producer_bytes(&rel_posix, raw)?;
        let digest = fs_blake3::hash_bytes(&canonical).to_hex();
        file_hashes.insert(rel_posix, digest);
    }

    finalize_merkle_report(file_hashes)
}

/// Compute the deterministic non-test producer-closure BLAKE3 Merkle root across
/// `closure_paths` at a specific git commit (`commit_sha`) using `git ls-tree`
/// and `git cat-file --batch` (zero worktrees, zero working-tree mutation).
///
/// Uses the exact same file selection, exclusion rules, Rust token stripping,
/// CRLF normalization, and manifest format as [`compute_producer_merkle_root`].
///
/// # Errors
/// Fails closed if `closure_paths` is empty, `commit_sha` cannot be resolved,
/// any declared path resolves to zero producer files at `commit_sha`, or any
/// git blob cannot be read.
pub fn compute_producer_merkle_root_at_commit(
    root: &Path,
    commit_sha: &str,
    closure_paths: &[String],
) -> Result<ProducerMerkleReport, String> {
    if closure_paths.is_empty() {
        return Err("producer_closure must list at least one producer file or directory".into());
    }
    let commit_trimmed = commit_sha.trim();
    if commit_trimmed.is_empty() || commit_trimmed.starts_with('-') {
        return Err(format!("invalid git commit reference {commit_sha:?}"));
    }
    let resolved = Command::new("git")
        .args(["rev-parse", "--verify", &format!("{commit_trimmed}^{{commit}}")])
        .current_dir(root)
        .output()
        .map_err(|e| format!("cannot resolve commit {commit_trimmed:?}: {e}"))?;
    if !resolved.status.success() {
        return Err(format!(
            "cannot resolve commit {commit_trimmed:?}: {}",
            String::from_utf8_lossy(&resolved.stderr).trim()
        ));
    }
    let resolved_commit = String::from_utf8(resolved.stdout)
        .map_err(|_| format!("git rev-parse returned non-UTF-8 for {commit_trimmed:?}"))?
        .trim()
        .to_string();

    let mut blob_oids: BTreeMap<String, String> = BTreeMap::new();
    for rel in closure_paths {
        let trimmed = validate_closure_rel_path(rel)?;
        let tree_out = Command::new("git")
            .args(["ls-tree", "-r", "-z", &resolved_commit, "--", &trimmed])
            .current_dir(root)
            .output()
            .map_err(|e| format!("git ls-tree failed for {trimmed:?} at {resolved_commit}: {e}"))?;
        if !tree_out.status.success() {
            return Err(format!(
                "git ls-tree failed for {trimmed:?} at {resolved_commit}: {}",
                String::from_utf8_lossy(&tree_out.stderr).trim()
            ));
        }

        let dir_prefix = format!("{trimmed}/");
        let mut matched_for_rel = 0usize;
        for record in tree_out.stdout.split(|&b| b == 0) {
            if record.is_empty() {
                continue;
            }
            let Some(tab) = record.iter().position(|&b| b == b'\t') else {
                return Err(format!(
                    "malformed git ls-tree record at {resolved_commit} for {trimmed:?}"
                ));
            };
            let header = std::str::from_utf8(&record[..tab])
                .map_err(|_| format!("non-UTF-8 git ls-tree header at {resolved_commit}"))?;
            let path = std::str::from_utf8(&record[tab + 1..])
                .map_err(|_| format!("non-UTF-8 git path at {resolved_commit} under {trimmed:?}"))?;
            let mut parts = header.split_ascii_whitespace();
            let (_mode, Some(kind), Some(oid)) = (parts.next(), parts.next(), parts.next()) else {
                return Err(format!(
                    "malformed git ls-tree header {header:?} at {resolved_commit}"
                ));
            };
            if kind != "blob" {
                continue;
            }

            let include = if path == trimmed {
                true
            } else if let Some(sub) = path.strip_prefix(&dir_prefix) {
                let mut components = sub.split('/').peekable();
                let mut ok = true;
                let mut file_name = "";
                while let Some(comp) = components.next() {
                    if is_excluded_dir_component(comp) {
                        ok = false;
                        break;
                    }
                    if components.peek().is_none() {
                        file_name = comp;
                    }
                }
                ok && is_producer_file(file_name)
            } else {
                false
            };

            if include {
                matched_for_rel += 1;
                blob_oids
                    .entry(path.to_string())
                    .or_insert_with(|| oid.to_string());
            }
        }
        if matched_for_rel == 0 {
            return Err(format!(
                "producer_closure path {trimmed:?} resolves to zero producer files at commit {resolved_commit}"
            ));
        }
    }

    let entries: Vec<(String, String)> = blob_oids.into_iter().collect();
    let mut child = Command::new("git")
        .args(["cat-file", "--batch"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn git cat-file --batch: {e}"))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "git cat-file --batch stdin unavailable".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "git cat-file --batch stdout unavailable".to_string())?;

    let mut file_hashes: BTreeMap<String, String> = BTreeMap::new();
    let entries_ref = &entries;
    let batch_result: Result<(), String> = std::thread::scope(|scope| {
        let writer = scope.spawn(move || -> Result<(), String> {
            for (_, oid) in entries_ref {
                stdin
                    .write_all(oid.as_bytes())
                    .and_then(|()| stdin.write_all(b"\n"))
                    .map_err(|e| format!("failed to write oid {oid} to git cat-file: {e}"))?;
            }
            stdin
                .flush()
                .map_err(|e| format!("failed to flush git cat-file stdin: {e}"))
        });

        let mut reader = BufReader::new(stdout);
        let mut header_line = String::new();
        for (rel_posix, expected_oid) in &entries {
            header_line.clear();
            let read = reader
                .read_line(&mut header_line)
                .map_err(|e| format!("failed reading git cat-file header for {rel_posix:?}: {e}"))?;
            if read == 0 {
                return Err(format!(
                    "unexpected EOF from git cat-file --batch for {rel_posix:?} ({expected_oid})"
                ));
            }
            let header = header_line.trim_end_matches(['\r', '\n']);
            let mut parts = header.split_ascii_whitespace();
            let (Some(oid), Some(kind), size_opt) = (parts.next(), parts.next(), parts.next())
            else {
                return Err(format!(
                    "malformed git cat-file header {header:?} for {rel_posix:?}"
                ));
            };
            if kind != "blob" || oid != expected_oid {
                return Err(format!(
                    "git cat-file returned {header:?} instead of blob {expected_oid} for {rel_posix:?}"
                ));
            }
            let size: usize = size_opt
                .ok_or_else(|| format!("missing blob size in {header:?} for {rel_posix:?}"))?
                .parse()
                .map_err(|e| format!("invalid blob size in {header:?} for {rel_posix:?}: {e}"))?;
            let mut raw = vec![0u8; size];
            reader
                .read_exact(&mut raw)
                .map_err(|e| format!("truncated blob body for {rel_posix:?} at {resolved_commit}: {e}"))?;
            let mut trailing = [0u8; 1];
            reader
                .read_exact(&mut trailing)
                .map_err(|e| format!("missing trailing newline after blob {rel_posix:?}: {e}"))?;
            if trailing[0] != b'\n' {
                return Err(format!(
                    "expected newline after git cat-file blob {rel_posix:?}, got {:?}",
                    trailing[0]
                ));
            }
            let canonical = canonicalize_producer_bytes(rel_posix, raw)?;
            let digest = fs_blake3::hash_bytes(&canonical).to_hex();
            file_hashes.insert(rel_posix.clone(), digest);
        }

        writer
            .join()
            .map_err(|_| "git cat-file writer thread panicked".to_string())??;
        Ok(())
    });

    let status = child
        .wait()
        .map_err(|e| format!("failed waiting for git cat-file --batch: {e}"))?;
    batch_result?;
    if !status.success() {
        return Err(format!(
            "git cat-file --batch exited with status {status} at {resolved_commit}"
        ));
    }

    finalize_merkle_report(file_hashes)
}

fn collect_producer_dir_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .collect();
    entries.sort();

    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_excluded_dir_component(name) {
            continue;
        }
        if path.is_dir() {
            collect_producer_dir_files(root, &path, out)?;
        } else if path.is_file() && is_producer_file(name) {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("failed to relativize {}: {e}", path.display()))?;
            out.push((rel.to_string_lossy().replace('\\', "/"), path));
        }
    }
    Ok(())
}

fn is_producer_file(file_name: &str) -> bool {
    file_name.ends_with(".rs")
        || file_name.ends_with(".fsim")
        || file_name.ends_with(".fsmcdpk")
        || file_name.ends_with(".fsicdpk")
        || file_name.ends_with(".tsv")
        || file_name.ends_with(".sh")
        || file_name.ends_with(".py")
        || file_name.ends_with(".json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comment_whitespace_and_cfg_test_edits_preserve_exact_merkle_digest() {
        let src_v1 = r#"
// Initial physics kernel comment
pub fn heat_flux(k: f64, dt: f64, dx: f64) -> f64 {
    -k * dt / dx
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unit_a() {
        assert!((heat_flux(2.0, 10.0, 0.5) + 40.0).abs() < 1e-12);
    }
}
"#;
        let src_v2 = r#"
/* Rewritten multi-line
   /* nested doc comment */
   with totally different spacing */
pub   fn   heat_flux( k : f64 , dt : f64 , dx : f64 ) -> f64 {
    -k*dt/dx
}

#[cfg(test)]
#[allow(unused)]
mod tests {
    use super::*;
    #[test]
    fn unit_a_rewritten_with_extra_cases() {
        let _x = "braces { } inside string literal";
        assert_eq!(1 + 1, 2);
    }
}

#[cfg(all(feature = "extra", test))]
fn helper_test_only() {
    let _y = 999;
}
"#;
        let t1 = strip_nontest_rust_tokens(src_v1);
        let t2 = strip_nontest_rust_tokens(src_v2);
        assert_eq!(
            fs_blake3::hash_bytes(&t1).to_hex(),
            fs_blake3::hash_bytes(&t2).to_hex(),
            "comment, whitespace, and #[cfg(test)] edits must produce identical producer digest\nt1={}\nt2={}",
            String::from_utf8_lossy(&t1),
            String::from_utf8_lossy(&t2)
        );
    }

    #[test]
    fn single_nontest_arithmetic_mutation_flips_merkle_digest() {
        let base = "pub fn flux(k: f64, dt: f64) -> f64 { -k * dt }\n";
        let mutated = "pub fn flux(k: f64, dt: f64) -> f64 { -k * dt * 1.0001 }\n";
        let h1 = fs_blake3::hash_bytes(&strip_nontest_rust_tokens(base)).to_hex();
        let h2 = fs_blake3::hash_bytes(&strip_nontest_rust_tokens(mutated)).to_hex();
        assert_ne!(h1, h2, "non-test arithmetic edit MUST flip Merkle digest");
    }

    #[test]
    fn gitless_temp_archive_produces_identical_producer_merkle_root() {
        let dir_a = std::env::temp_dir().join(format!("fs_m5_a_{}", std::process::id()));
        let dir_b = std::env::temp_dir().join(format!("fs_m5_b_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
        for d in [&dir_a, &dir_b] {
            std::fs::create_dir_all(d.join("crates/demo/src")).unwrap();
            std::fs::create_dir_all(d.join("scripts/e2e")).unwrap();
            std::fs::write(
                d.join("crates/demo/src/lib.rs"),
                "pub fn solve(x: f64) -> f64 { x * 2.0 }\n#[cfg(test)]\nmod t { fn a() {} }\n",
            )
            .unwrap();
            std::fs::write(d.join("scripts/e2e/run.sh"), "#!/bin/sh\necho ok\n").unwrap();
        }
        // Put a fake `.git` dir in dir_a, keep dir_b completely git-less (DSR export tarball!).
        std::fs::create_dir_all(dir_a.join(".git")).unwrap();
        // Add an extra test in dir_b that must NOT change the digest.
        std::fs::write(
            dir_b.join("crates/demo/src/lib.rs"),
            "// DSR archive comment\npub fn solve(x: f64) -> f64 { x * 2.0 }\n#[cfg(test)]\nmod t { fn b() { let z = 42; } }\n",
        )
        .unwrap();

        let closure = vec!["crates/demo/src".to_string(), "scripts/e2e/run.sh".to_string()];
        let rep_a = compute_producer_merkle_root(&dir_a, &closure).expect("merkle A");
        let rep_b = compute_producer_merkle_root(&dir_b, &closure).expect("merkle B");
        assert_eq!(rep_a.file_count, 2);
        assert_eq!(rep_a.root_hex, rep_b.root_hex);
        assert_eq!(rep_a.root_hex.len(), 64);

        // Now mutate a single non-test arithmetic constant in dir_b -> MUST flip!
        std::fs::write(
            dir_b.join("crates/demo/src/lib.rs"),
            "pub fn solve(x: f64) -> f64 { x * 2.1 }\n",
        )
        .unwrap();
        let rep_mut = compute_producer_merkle_root(&dir_b, &closure).expect("merkle mutated");
        assert_ne!(rep_a.root_hex, rep_mut.root_hex);
    }

    #[test]
    fn missing_producer_path_refuses_fail_closed() {
        let root = std::env::temp_dir();
        let err = compute_producer_merkle_root(&root, &["no/such/file.rs".to_string()])
            .expect_err("missing path must fail closed");
        assert!(err.contains("does not exist"));
    }

    #[test]
    fn commit_merkle_matches_live_and_tracks_historical_commits_without_worktrees() {
        let repo = std::env::temp_dir().join(format!("fs_m5_commit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        std::fs::create_dir_all(repo.join("crates/demo/src/tests")).unwrap();
        std::fs::create_dir_all(repo.join("scripts/e2e")).unwrap();
        std::fs::write(
            repo.join("crates/demo/src/lib.rs"),
            "pub fn flux(x: f64) -> f64 { x * 2.0 }\n#[cfg(test)]\nmod t { fn a() {} }\n",
        )
        .unwrap();
        // Excluded tests directory file must be ignored identically by both live and commit paths.
        std::fs::write(repo.join("crates/demo/src/tests/ignored.rs"), "pub fn x() {}\n").unwrap();
        std::fs::write(repo.join("scripts/e2e/run.sh"), "#!/bin/sh\necho v1\n").unwrap();

        let git = |args: &[&str]| {
            let output = Command::new("git")
                .args(args)
                .current_dir(&repo)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&["init", "-q", "-b", "main"]);
        git(&["config", "user.email", "m5-commit@example.invalid"]);
        git(&["config", "user.name", "m5-commit"]);
        git(&["add", "."]);
        git(&["commit", "-qm", "v1"]);
        let c1 = git(&["rev-parse", "HEAD"]);

        let closure = vec!["crates/demo/src".to_string(), "scripts/e2e/run.sh".to_string()];
        let live_v1 = compute_producer_merkle_root(&repo, &closure).unwrap();
        let commit_v1 = compute_producer_merkle_root_at_commit(&repo, &c1, &closure).unwrap();
        assert_eq!(live_v1, commit_v1, "clean checkout commit hash must match live bit-for-bit");
        assert_eq!(commit_v1.file_count, 2);

        // Commit v2 changes only comments and #[cfg(test)] -> hash must stay identical to c1!
        std::fs::write(
            repo.join("crates/demo/src/lib.rs"),
            "// comment edit\npub fn flux(x: f64) -> f64 { x * 2.0 }\n#[cfg(test)]\nmod t { fn b() { let _ = 1; } }\n",
        )
        .unwrap();
        git(&["add", "crates/demo/src/lib.rs"]);
        git(&["commit", "-qm", "v2 comment only"]);
        let c2 = git(&["rev-parse", "HEAD"]);
        let commit_v2 = compute_producer_merkle_root_at_commit(&repo, &c2, &closure).unwrap();
        assert_eq!(commit_v2.root_hex, commit_v1.root_hex);

        // Commit v3 mutates a non-test constant -> c3 differs, while c1 still hashes to live_v1!
        std::fs::write(
            repo.join("crates/demo/src/lib.rs"),
            "pub fn flux(x: f64) -> f64 { x * 2.5 }\n",
        )
        .unwrap();
        git(&["add", "crates/demo/src/lib.rs"]);
        git(&["commit", "-qm", "v3 physics edit"]);
        let c3 = git(&["rev-parse", "HEAD"]);
        let live_v3 = compute_producer_merkle_root(&repo, &closure).unwrap();
        let commit_v3 = compute_producer_merkle_root_at_commit(&repo, &c3, &closure).unwrap();
        let commit_v1_later = compute_producer_merkle_root_at_commit(&repo, &c1, &closure).unwrap();
        assert_eq!(live_v3, commit_v3);
        assert_ne!(commit_v3.root_hex, commit_v1.root_hex);
        assert_eq!(commit_v1_later.root_hex, commit_v1.root_hex);

        // Unknown commit fails closed.
        assert!(compute_producer_merkle_root_at_commit(
            &repo,
            "0000000000000000000000000000000000000000",
            &closure
        )
        .is_err());

        let _ = std::fs::remove_dir_all(&repo);
    }
}
