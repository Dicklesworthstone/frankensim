"""Run one E2E stage with bounded capture and POSIX session drain.

The stdio paths belong to the runner, not to the child. The containment
boundary is the new POSIX session; commands must keep their workers in it.
The leader stays unreaped until inspection and signalling are finished.
"""

from contextlib import ExitStack
from dataclasses import dataclass
import os
import selectors
import signal
import subprocess
import sys
import time


POLL_SECONDS = 0.05
TERM_GRACE_SECONDS = 10
KILL_GRACE_SECONDS = 2


@dataclass(frozen=True)
class Outcome:
    reason: str
    child_status: int
    captured_bytes: int
    drain: str

    def emit(self, receipt, elapsed_ns):
        print(self.reason, self.child_status, self.captured_bytes, self.drain, elapsed_ns,
              sep="\t", file=receipt)


class Capture:
    def __init__(self, selector, process, stdout, stderr, limit):
        self.selector = selector
        self.limit = limit
        self.written = 0
        self.overflow = False
        for pipe, output in ((process.stdout, stdout), (process.stderr, stderr)):
            descriptor = pipe.fileno()
            os.set_blocking(descriptor, False)
            selector.register(descriptor, selectors.EVENT_READ, output)

    def pending(self):
        return bool(self.selector.get_map())

    def read(self, seconds=POLL_SECONDS):
        if not self.pending():
            time.sleep(seconds)
            return
        for event, _ in self.selector.select(seconds):
            available = self.limit - self.written
            try:
                data = os.read(event.fd, 65536 if self.overflow else min(65536, available + 1))
            except BlockingIOError:
                continue
            if not data:
                self.selector.unregister(event.fd)
                continue
            admitted = data[:available]
            if admitted:
                written = event.data.write(admitted)
                self.written += written
                if written != len(admitted):
                    raise OSError("short retained output write")
            self.overflow |= len(data) > available


def leader_exited(process):
    return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def live_members(leader):
    listing = subprocess.run(
        ["/bin/ps", "-axo", "pid=,pgid=,stat="],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=1,
    )
    members = []
    for line in listing.stdout.splitlines():
        pid, group, state = line.split()
        pid, group = int(pid), int(group)
        if pid == leader or state.startswith(b"Z"):
            continue
        try:
            if group == leader or os.getsid(pid) == leader:
                members.append((pid, group))
        except ProcessLookupError:
            continue
    return members


def signal_group(leader, signum):
    try:
        os.killpg(leader, signum)
        return True
    except (ProcessLookupError, PermissionError):
        # Some hosts refuse group-directed signals even for owned children.
        return False


def signal_session(leader, signum):
    signalled_group = signal_group(leader, signum)
    if not signalled_group:
        try:
            # The unreaped leader still pins this PID.
            os.kill(leader, signum)
        except ProcessLookupError:
            pass
    for pid, group in live_members(leader):
        if signalled_group and group == leader:
            continue
        # A worker may have formed a separate process group. Recheck its
        # session immediately before signalling, and pin it where supported.
        descriptor = None
        try:
            if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                descriptor = os.pidfd_open(pid)
            if os.getsid(pid) == leader:
                if descriptor is None:
                    os.kill(pid, signum)
                else:
                    signal.pidfd_send_signal(descriptor, signum)
        except ProcessLookupError:
            continue
        finally:
            if descriptor is not None:
                os.close(descriptor)


def drain(process, capture):
    if leader_exited(process) and not live_members(process.pid):
        capture.read(0)
        if not capture.pending():
            return "clean"
    for signum, grace, disposition in (
        (signal.SIGTERM, TERM_GRACE_SECONDS, "terminated"),
        (signal.SIGKILL, KILL_GRACE_SECONDS, "killed"),
    ):
        signal_session(process.pid, signum)
        deadline = time.monotonic() + grace
        while True:
            if leader_exited(process) and not capture.pending() and not live_members(process.pid):
                return disposition
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            capture.read(min(POLL_SECONDS, remaining))
            if signum == signal.SIGKILL and time.monotonic() < deadline:
                # Sweep again in case a last worker forked during escalation.
                signal_session(process.pid, signal.SIGKILL)
    return "incomplete"


def drive(process, capture, wall_deadline, cancel_at_ns, interrupted):
    pipe_deadline = None
    while True:
        capture.read()
        now = time.monotonic_ns()
        if interrupted():
            return "interrupted"
        if capture.overflow:
            return "output-budget"
        if cancel_at_ns and now >= cancel_at_ns:
            return "cancelled"
        if now >= wall_deadline:
            return "wall-budget"
        if leader_exited(process):
            if live_members(process.pid):
                return "left-descendants"
            if not capture.pending():
                return "exit"
            if pipe_deadline is None:
                pipe_deadline = now + 250_000_000
            elif now >= pipe_deadline:
                return "unowned-output"


def child_status(process):
    if not leader_exited(process):
        return -1
    status = process.wait(timeout=POLL_SECONDS)
    return status if status >= 0 else 128 - status


def supervise(command, stdout_path, stderr_path, limit, wall, cancel_at_ns, interrupted):
    if interrupted() or (cancel_at_ns and time.monotonic_ns() >= cancel_at_ns):
        reason = "interrupted" if interrupted() else "cancelled"
        return Outcome(reason, -1, 0, "not-started")
    wall_deadline = time.monotonic_ns() + wall * 1_000_000_000
    try:
        with ExitStack() as stack:
            stdout = stack.enter_context(open(stdout_path, "xb", buffering=0))
            stderr = stack.enter_context(open(stderr_path, "xb", buffering=0))
            selector = stack.enter_context(selectors.DefaultSelector())
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            stack.callback(process.stderr.close)
            stack.callback(process.stdout.close)
            capture = None
            try:
                capture = Capture(selector, process, stdout, stderr, limit)
                reason = drive(process, capture, wall_deadline, cancel_at_ns, interrupted)
                disposition = "clean" if reason == "exit" else drain(process, capture)
                return Outcome(reason, child_status(process), capture.written, disposition)
            except (OSError, ValueError, subprocess.SubprocessError):
                # Capture or inspection failed after spawn. Do not wait
                # unboundedly or report this as an ordinary child exit.
                disposition = "incomplete"
                try:
                    signal_session(process.pid, signal.SIGKILL)
                    deadline = time.monotonic() + KILL_GRACE_SECONDS
                    while time.monotonic() < deadline:
                        if leader_exited(process) and not live_members(process.pid):
                            disposition = "killed"
                            break
                        time.sleep(POLL_SECONDS)
                    status = child_status(process)
                except (OSError, ValueError, subprocess.SubprocessError):
                    status = -1
                return Outcome("supervisor-failure", status, capture.written if capture else 0, disposition)
    except OSError:
        return Outcome("spawn-refused", -1, 0, "not-started")


def main():
    if sys.argv[1:] == ["--check"]:
        if not all(hasattr(os, key) for key in ("waitid", "WNOWAIT", "getsid", "killpg")):
            return 1
        try:
            subprocess.run(["/bin/ps", "-axo", "pid=,pgid=,stat="], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=True, timeout=1)
        except (OSError, subprocess.SubprocessError):
            return 1
        return 0
    receipt_path, stdout_path, stderr_path, limit, wall, cancel_at_ns = sys.argv[1:7]
    interrupted = False

    def request_stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, request_stop)
    with open(receipt_path, "x", encoding="ascii") as receipt:
        started = time.monotonic_ns()
        outcome = supervise(sys.argv[7:], stdout_path, stderr_path, int(limit), int(wall),
                            int(cancel_at_ns), lambda: interrupted)
        outcome.emit(receipt, time.monotonic_ns() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
