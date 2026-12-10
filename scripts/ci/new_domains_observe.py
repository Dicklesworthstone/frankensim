"""Project bounded runner records into the frozen native fs-obs event schema."""

import hashlib
import os
import re
import stat
import subprocess
from pathlib import Path


WIRE_SCHEMA = 1
IDENTITY_VERSION = 10
IDENTITY_DOMAIN = "org.frankensim.fs-obs.event-content.v10"
JOURNAL_NAME = "observations.events.jsonl"
MAX_JOURNAL_BYTES = 2 * 1024 * 1024
TOKEN = re.compile(r"[a-z0-9][a-z0-9._-]{0,95}")
DIGEST = re.compile(r"[0-9a-f]{64}")
SEED = re.compile(r"[0-9]{1,20}")


class Refusal(Exception):
    def __init__(self, exit_class, message):
        super().__init__(message)
        self.exit_class = exit_class


def native(binary, args, payload=b""):
    try:
        result = subprocess.run(
            [binary, *args], input=payload, capture_output=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Refusal(18, "native fs-obs-journal unavailable") from error
    if result.returncode != 0:
        raise Refusal(17, "native fs-obs-journal refused the projection")
    if len(result.stdout) > MAX_JOURNAL_BYTES:
        raise Refusal(14, "native observation journal exceeds its byte cap")
    return result.stdout


def check_contract(binary):
    expected = f"{WIRE_SCHEMA} {IDENTITY_VERSION} {IDENTITY_DOMAIN}\n".encode()
    if native(binary, ["--contract"]) != expected:
        raise Refusal(17, "native fs-obs-journal contract mismatch")


def matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def read_retained(path, cap):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise Refusal(17, "native observation input must be a regular file")
            data = source.read(cap + 1)
    except OSError as error:
        raise Refusal(17, "native observation input missing or unreadable") from error
    if len(data) > cap:
        raise Refusal(14, "native observation input exceeds its byte cap")
    return data


class Projection:
    def __init__(self, header, case_cap):
        version = header.get("obs_event_identity_version")
        self.manifest_sha256 = header.get("obs_manifest_sha256")
        if version != str(IDENTITY_VERSION) or not matches(DIGEST, self.manifest_sha256):
            raise Refusal(17, "unknown native event identity or invalid manifest digest")
        self.row_cap = 1 + 4 * case_cap  # manifest, up to three stages, one verdict per case
        self.rows = [f"1\tmanifest\t{self.manifest_sha256}\n"]
        self.case_cap = case_cap
        self.seeds = {}
        self.terminals = set()
        self.finalized = set()

    def record(self, event):
        kind = event["event"]
        if kind not in ("case-selected", "case-terminal", "stage-terminal"):
            return
        case = event.get("case")
        if not matches(TOKEN, case):
            raise Refusal(17, "invalid native observation case id")
        if kind == "case-selected":
            seed = event.get("obs_seed")
            if case in self.seeds or not matches(SEED, seed) or int(seed) >= 2**64:
                raise Refusal(17, "invalid native observation case selection or seed")
            if len(self.seeds) >= self.case_cap:
                raise Refusal(14, "native observation case cap exceeded")
            self.seeds[case] = str(int(seed))
            return
        if case not in self.seeds or case in self.terminals:
            raise Refusal(17, "native observation outside a selected case lifecycle")
        status = event.get("status")
        if not matches(TOKEN, status):
            raise Refusal(17, "invalid native observation status")
        if kind == "stage-terminal":
            stage = event.get("stage")
            drain = event.get("drain")
            if stage not in ("production", "repeat", "checker"):
                raise Refusal(17, "invalid native stage")
            if drain in ("incomplete", "not-started"):
                return
            if drain not in ("clean", "terminated", "killed"):
                raise Refusal(17, "invalid native drain disposition")
            key = (case, stage)
            if key in self.finalized:
                raise Refusal(17, "duplicate native stage finalization")
            self.finalized.add(key)
            row = f"finalized\t{case}\t{stage}\t{status}"
            if drain != "clean":
                row += f"\t{drain}"
        else:
            reason = event.get("reason")
            if not matches(TOKEN, reason):
                raise Refusal(17, "invalid native case terminal reason")
            self.terminals.add(case)
            row = f"case\t{case}\t{status}\t{reason}\t{self.seeds[case]}"
        if len(self.rows) >= self.row_cap:
            raise Refusal(14, "native observation row cap exceeded")
        self.rows.append(f"{event['seq']}\t{row}\n")

    def render(self, binary):
        if not self.terminals or self.terminals != self.seeds.keys():
            raise Refusal(17, "native observation requires every selected case terminal")
        payload = "".join(self.rows).encode("ascii")
        session = hashlib.sha256(b"frankensim.new-domains.observations.v1\0" + payload)
        wire = native(binary, [str(IDENTITY_VERSION), session.hexdigest()], payload)
        if not wire.endswith(b"\n") or wire.count(b"\n") != len(self.rows):
            raise Refusal(17, "native observation event count mismatch")
        metadata = {
            "wire_schema": WIRE_SCHEMA,
            "event_identity_version": IDENTITY_VERSION,
            "event_identity_domain": IDENTITY_DOMAIN,
            "file": JOURNAL_NAME,
            "sha256": hashlib.sha256(wire).hexdigest(),
            "event_count": len(self.rows),
        }
        return wire, metadata

    def retain(self, binary, directory):
        wire, metadata = self.render(binary)
        with (Path(directory) / JOURNAL_NAME).open("xb") as destination:
            destination.write(wire)
        return metadata

    def verify(self, binary, directory, recorded):
        check_contract(binary)
        wire, metadata = self.render(binary)
        if (
            not isinstance(recorded, dict)
            or type(recorded.get("wire_schema")) is not int
            or type(recorded.get("event_count")) is not int
            or metadata != recorded
            or wire != read_retained(Path(directory) / JOURNAL_NAME, MAX_JOURNAL_BYTES)
        ):
            raise Refusal(17, "retained native observation journal disagrees with replay")


def from_header(header, case_cap):
    if {"obs_event_identity_version", "obs_manifest_sha256"} & header.keys():
        return Projection(header, case_cap)
    return None


if __name__ == "__main__":
    import sys

    try:
        check_contract(sys.argv[1])
    except Refusal as error:
        print(f"native observation refusal class={error.exit_class}: {error}", file=sys.stderr)
        sys.exit(error.exit_class)
