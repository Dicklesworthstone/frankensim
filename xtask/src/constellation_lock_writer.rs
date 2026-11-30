//! Canonical xtask lock rendering and same-directory atomic publication.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_CONSTELLATION_LOCK_TEMP_SUFFIX: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub struct ConstellationEntry {
    pub lib: String,
    pub dir: PathBuf,
    pub version: String,
    pub git_head: String,
    pub remote: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockRow {
    pub lib: String,
    pub version: String,
    pub git_head: String,
    pub remote: String,
    pub path: String,
}

pub const CONSTELLATION_LOCK_SCHEMA: &str = "frankensim-constellation-lock-v2";
pub const CONSTELLATION_LOCK_IDENTITY_VERSION: u32 = 1;
pub const CONSTELLATION_LOCK_IDENTITY_DOMAIN: &str = "org.frankensim.xtask.constellation-lock.v1";
pub const CONSTELLATION_LOCK_WRITER_IDENTITY_VERSION: u32 = 3;
pub const CONSTELLATION_LOCK_WRITER_IDENTITY_DOMAIN: &str =
    "org.frankensim.xtask.constellation-lock-writer.v3";
pub const CONSTELLATION_LOCK_NOTE: &str = "lock_hash covers (lib, version, git_head) only — paths are per-machine; remote is transport for bootstrap-constellation (content identity is the git head)";
pub fn render_lock_rows(rows: &[LockRow], lock_hash: &str) -> String {
    let mut s = String::new();
    s.push_str("{\n  \"schema\": \"");
    s.push_str(CONSTELLATION_LOCK_SCHEMA);
    s.push_str("\",\n  \"identity_domain\": \"");
    s.push_str(CONSTELLATION_LOCK_IDENTITY_DOMAIN);
    let _ = write!(
        s,
        "\",\n  \"identity_version\": {CONSTELLATION_LOCK_IDENTITY_VERSION}"
    );
    s.push_str(",\n  \"lock_hash\": \"");
    s.push_str(lock_hash);
    s.push_str("\",\n  \"note\": \"");
    s.push_str(&json_escape(CONSTELLATION_LOCK_NOTE));
    s.push_str("\",\n");
    s.push_str("  \"libraries\": [\n");
    for (index, row) in rows.iter().enumerate() {
        let comma = if index + 1 == rows.len() { "" } else { "," };
        let _ = writeln!(
            s,
            "    {{\"lib\": \"{}\", \"version\": \"{}\", \"git_head\": \"{}\", \"remote\": \"{}\", \"path\": \"{}\"}}{comma}",
            json_escape(&row.lib),
            json_escape(&row.version),
            json_escape(&row.git_head),
            json_escape(&row.remote),
            json_escape(&row.path),
        );
    }
    s.push_str("  ]\n}\n");
    s
}

pub fn render_lockfile(entries: &[ConstellationEntry], hash: u64) -> String {
    let rows = entries
        .iter()
        .map(|entry| LockRow {
            lib: entry.lib.clone(),
            version: entry.version.clone(),
            git_head: entry.git_head.clone(),
            remote: entry.remote.clone(),
            path: entry.dir.display().to_string(),
        })
        .collect::<Vec<_>>();
    render_lock_rows(&rows, &format!("{hash:016x}"))
}

pub fn write_constellation_lock(
    path: &Path,
    entries: &[ConstellationEntry],
    hash: u64,
) -> std::io::Result<()> {
    let identity_domain = CONSTELLATION_LOCK_WRITER_IDENTITY_DOMAIN;
    let identity_version = CONSTELLATION_LOCK_WRITER_IDENTITY_VERSION;
    let document = render_lockfile(entries, hash);
    debug_assert!(!document.contains(&format!("\"identity_domain\": \"{identity_domain}\"")));
    let file_name = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "constellation lock path has no file name",
        )
    })?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (temporary, mut staging) = (0..128)
        .find_map(|_| {
            let suffix = NEXT_CONSTELLATION_LOCK_TEMP_SUFFIX.fetch_add(1, Ordering::Relaxed);
            let mut temporary_name = file_name.to_os_string();
            temporary_name.push(format!(".tmp.{}.{suffix}", std::process::id()));
            let temporary = parent.join(temporary_name);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
            {
                Ok(file) => Some(Ok((temporary, file))),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(error) => Some(Err(error)),
            }
        })
        .transpose()?
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "constellation lock writer {identity_domain}@{identity_version} could not reserve a staging file beside {}",
                    path.display()
                ),
            )
        })?;
    staging.write_all(document.as_bytes()).map_err(|error| {
        std::io::Error::new(
            error.kind(),
            format!(
                "constellation lock writer {identity_domain}@{identity_version} could not stage {} in retained file {}: {error}",
                path.display(),
                temporary.display()
            ),
        )
    })?;
    staging.sync_all().map_err(|error| {
        std::io::Error::new(
            error.kind(),
            format!(
                "constellation lock writer {identity_domain}@{identity_version} could not make retained staging file {} durable for {}: {error}",
                temporary.display(),
                path.display()
            ),
        )
    })?;
    drop(staging);
    std::fs::rename(&temporary, path).map_err(|error| {
        std::io::Error::new(
            error.kind(),
            format!(
                "constellation lock writer {identity_domain}@{identity_version} could not atomically replace {} from retained staging file {}: {error}",
                path.display(),
                temporary.display()
            ),
        )
    })?;
    if let Ok(directory) = std::fs::File::open(parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_advances_past_a_full_range_of_retained_staging_names() {
        let start = NEXT_CONSTELLATION_LOCK_TEMP_SUFFIX.load(Ordering::Relaxed);
        let parent = std::env::temp_dir().join(format!(
            "frankensim-lock-writer-test-{}-{start}",
            std::process::id()
        ));
        std::fs::create_dir(&parent).unwrap();
        let destination = parent.join("constellation.lock");
        std::fs::write(&destination, "accepted").unwrap();
        for suffix in start..start + 128 {
            let staged = parent.join(format!(
                "constellation.lock.tmp.{}.{suffix}",
                std::process::id()
            ));
            std::fs::write(staged, "retained diagnostic").unwrap();
        }

        let error = write_constellation_lock(&destination, &[], 7).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read_to_string(&destination).unwrap(), "accepted");
        write_constellation_lock(&destination, &[], 7).unwrap();
        assert_eq!(
            std::fs::read_to_string(&destination).unwrap(),
            render_lockfile(&[], 7)
        );
        std::fs::remove_dir_all(parent).unwrap();
    }
}
