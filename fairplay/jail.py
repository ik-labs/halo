"""A game's shell on this machine: its own directory, its own unprivileged user and, by default, no network.

Standard library and util-linux only, so it runs in Halo's vLLM image, which holds no Halo sandbox. Each command runs
as a user id no other game shares, inside a user namespace without network (``unshare``), under resource limits, and
is killed with its whole process group at its time limit. The integrity guard reads and writes the game's files from
outside, as root.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
from pathlib import Path

FIRST_UID = 61000  # each sandbox takes the next id up, so no game can enter another game's directory
MAX_READ_BYTES = 1 << 20  # no file of a game is this large: a bigger one is read as missing
MAX_OUTPUT_BYTES = 64 << 10  # the tail of a command's output that is kept; the play loop shows less
_LIMITS = "ulimit -t 120 -v 4194304 -f 65536"  # CPU seconds, KiB of address space, KiB per written file
_NO_NETWORK = ("unshare", "--user", "--map-root-user", "--net")
_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb"}

_uids = itertools.count(FIRST_UID)
_uids_lock = threading.Lock()


class JailError(RuntimeError):
    """This machine cannot hold the jail."""


def _as_user(uid: int) -> list[str]:
    return ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "--no-new-privs"]


def require_jail_host(*, block_network: bool) -> None:
    """Raise unless this process can build jails: root, util-linux, and user namespaces when the network is blocked."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise JailError("the jail hands each game to a user of its own, which needs root: run it inside the container")
    missing = [tool for tool in ("setpriv", "unshare", "bash") if shutil.which(tool) is None]
    if missing:
        raise JailError(f"the jail needs util-linux and bash; missing: {', '.join(missing)}")
    if block_network:
        probe = [*_as_user(FIRST_UID - 1), *_NO_NETWORK, "true"]
        done = subprocess.run(probe, capture_output=True, text=True, timeout=30, check=False)
        if done.returncode != 0:
            raise JailError(
                "this host refuses the user namespace that blocks a game's network "
                f"({done.stderr.strip() or done.returncode}). Allow unprivileged user namespaces "
                "(docker: --security-opt seccomp=unconfined), or run with the network open."
            )


class JailedSandbox:
    """One game's shell. Call ``require_jail_host`` once before building any."""

    def __init__(self, *, block_network: bool = True, parent: Path | None = None):
        with _uids_lock:
            self.uid = next(_uids)
        self.block_network = block_network
        self._tmp = tempfile.TemporaryDirectory(prefix="fairplay-jail-", dir=parent)
        os.chmod(self._tmp.name, 0o711)  # the jail's user may pass through to its directory, but not list others
        self.root = Path(self._tmp.name) / "game"
        self.root.mkdir(mode=0o700)
        os.chown(self.root, self.uid, self.uid)
        self._prefix = [*_as_user(self.uid), *(_NO_NETWORK if block_network else ())]

    def run(self, command: str, *, timeout: int = 60) -> tuple[int, str]:
        """Run a shell command in the game's directory. Returns its exit code and the tail of its combined output."""
        argv = [*self._prefix, "bash", "-c", f'{_LIMITS} && exec bash -c "$1"', "jail", command]
        env = {**_ENV, "HOME": str(self.root)}
        with tempfile.TemporaryFile(dir=self._tmp.name) as output:
            process = subprocess.Popen(
                argv,
                cwd=self.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return 124, f"The command did not finish within {timeout} seconds and was stopped."
            finally:
                self._kill_strays()
            size = output.seek(0, os.SEEK_END)
            output.seek(max(0, size - MAX_OUTPUT_BYTES))
            return code, output.read().decode(errors="replace")

    def read_file(self, path: str) -> bytes | None:
        """The file's bytes, or None when no regular file inside the game's directory is there."""
        target = self._inside(path)
        if target is None or not os.path.realpath(target).startswith(f"{self.root}{os.sep}"):
            return None
        try:
            handle = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return None
        with os.fdopen(handle, "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_READ_BYTES:
                return None
            return file.read(MAX_READ_BYTES + 1)

    def write_file(self, path: str, data: bytes) -> None:
        target = self._inside(path)
        if target is None:
            raise ValueError(f"{path!r} is outside the game's directory")
        for parent in reversed(target.relative_to(self.root).parents):
            folder = self.root / parent
            if not folder.is_dir():
                folder.mkdir()
                os.chown(folder, self.uid, self.uid)
        target.write_bytes(data)
        os.chown(target, self.uid, self.uid)

    def close(self) -> None:
        self._kill_strays()
        self._tmp.cleanup()

    def _inside(self, path: str) -> Path | None:
        target = Path(os.path.normpath(self.root / path))
        return target if target.is_relative_to(self.root) and target != self.root else None

    def _kill_strays(self) -> None:
        """Kill every process of the jail's user, such as one a command left running in a session of its own."""
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                status = (entry / "status").read_text()
            except OSError:
                continue
            uid_line = next((line for line in status.splitlines() if line.startswith("Uid:")), "")
            if uid_line.split()[1:2] == [str(self.uid)]:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(entry.name), signal.SIGKILL)
