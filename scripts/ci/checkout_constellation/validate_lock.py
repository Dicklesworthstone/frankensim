# Helper of scripts/ci/checkout_constellation.sh (run as python3 -I validate_lock.py ...).
import hashlib
import json
import pathlib
import re
import sys
import unicodedata

path = pathlib.Path(sys.argv[1])
with path.open("rb") as source:
    raw = source.read(1_048_577)
if len(raw) > 1_048_576:
    raise SystemExit("constellation lock exceeds the 1 MiB parser bound")

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result

text = raw.decode("utf-8")
document = json.loads(text, object_pairs_hook=unique_object)
expected_top_keys = {
    "schema", "identity_domain", "identity_version", "lock_hash", "note", "libraries",
}
if set(document) != expected_top_keys:
    raise SystemExit("constellation lock has missing or unknown top-level fields")
if document.get("schema") != "frankensim-constellation-lock-v2":
    raise SystemExit("unsupported constellation lock schema")
identity_domain = document.get("identity_domain")
if not isinstance(identity_domain, str):
    raise SystemExit("constellation lock identity domain must be a string")
if identity_domain != "org.frankensim.xtask.constellation-lock.v1":
    raise SystemExit("unsupported constellation lock identity domain")
identity_version = document.get("identity_version")
# bool is an int subclass in Python; exact type admission keeps true from
# impersonating identity version 1.
if type(identity_version) is not int:
    raise SystemExit("constellation lock identity version must be an integer")
if identity_version != 1:
    raise SystemExit("unsupported constellation lock identity version")
note = (
    "lock_hash covers (lib, version, git_head) only — paths are per-machine; "
    "remote is transport for bootstrap-constellation (content identity is the git head)"
)
if document.get("note") != note:
    raise SystemExit("constellation lock identity note is not canonical")
lock_hash = document.get("lock_hash")
if not isinstance(lock_hash, str) or not re.fullmatch(r"[0-9a-f]{16}", lock_hash):
    raise SystemExit("constellation lock hash is not canonical lowercase hex")
rows = document.get("libraries")
if not isinstance(rows, list) or not rows:
    raise SystemExit("constellation lock has no libraries")
expected = {
    "asupersync", "franken_networkx", "franken_numpy", "frankenpandas",
    "frankenscipy", "frankensqlite", "frankentorch",
}
seen = set()
entry_lines = []
for row in rows:
    if not isinstance(row, dict) or set(row) != {"lib", "version", "git_head", "remote", "path"}:
        raise SystemExit("constellation lock row has missing or unknown fields")
    values = [row["lib"], row["version"], row["git_head"], row["remote"], row["path"]]
    if not all(isinstance(value, str) and value for value in values):
        raise SystemExit("constellation lock row has a missing/non-string field")
    lib, version, head, remote, _local_path = values
    if lib in seen:
        raise SystemExit(f"duplicate constellation library: {lib}")
    seen.add(lib)
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head):
        raise SystemExit(f"invalid git head for {lib}")
    if any(
        any(unicodedata.category(character) in {"Cc", "Cs"} for character in value)
        for value in values
    ):
        raise SystemExit(f"control character in lock row for {lib}")
    entry_lines.append("\t".join((lib, version, head, remote)))
if seen != expected:
    missing = sorted(expected - seen)
    extra = sorted(seen - expected)
    raise SystemExit(f"constellation library set mismatch: missing={missing}, extra={extra}")

identity = "".join(
    f'{row["lib"]}={row["version"]}@{row["git_head"]}\n'
    for row in sorted(rows, key=lambda candidate: candidate["lib"])
)
value = 0xcbf29ce484222325
for byte in identity.encode():
    value ^= byte
    value = (value * 0x100000001b3) & 0xffffffffffffffff
if f"{value:016x}" != lock_hash:
    raise SystemExit("constellation lock hash disagrees with its declared rows")

# The Rust consumers accept one exact byte grammar, not merely an equivalent
# JSON object. Re-render with the same key order, spacing, escaping, and
# caller-supplied library order so whitespace or object-key rearrangement
# cannot create a shell-only accepted lock.
def quoted(value):
    return json.dumps(value, ensure_ascii=False)

canonical_rows = []
for row in rows:
    canonical_rows.append(
        "    {\"lib\": " + quoted(row["lib"])
        + ", \"version\": " + quoted(row["version"])
        + ", \"git_head\": " + quoted(row["git_head"])
        + ", \"remote\": " + quoted(row["remote"])
        + ", \"path\": " + quoted(row["path"])
        + "}"
    )
canonical = (
    "{\n"
    + "  \"schema\": " + quoted(document["schema"]) + ",\n"
    + "  \"identity_domain\": " + quoted(identity_domain) + ",\n"
    + f"  \"identity_version\": {identity_version},\n"
    + "  \"lock_hash\": " + quoted(lock_hash) + ",\n"
    + "  \"note\": " + quoted(document["note"]) + ",\n"
    + "  \"libraries\": [\n"
    + ",\n".join(canonical_rows)
    + "\n  ]\n}\n"
)
if text != canonical:
    raise SystemExit("constellation lock is valid JSON but not canonical")
print(f"@lock-sha256\t{hashlib.sha256(raw).hexdigest()}")
print("\n".join(entry_lines))
