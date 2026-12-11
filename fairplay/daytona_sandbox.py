"""One Daytona sandbox holding one game, for runs outside the Halo image.

Halo's own ``daytona`` sandbox backend serves training inside the image. This client needs only the standard
library, so a probe can run from any machine while the model's commands execute in Daytona, never locally.
"""

from __future__ import annotations

import io
import json
import re
import shlex
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

DAYTONA_API_URL = "https://app.daytona.io/api"
STARTING_STATES = frozenset({"creating", "pending_build", "building_snapshot", "pulling_snapshot", "starting"})


class DaytonaError(RuntimeError):
    """Daytona refused a request or did not answer. The message never contains the API key."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def delete_leftover_sandboxes(api_key: str, api_url: str = DAYTONA_API_URL) -> int:
    """Delete every sandbox this module created and left behind. Returns how many deletions Daytona accepted.

    Only sandboxes named ``fairplay-*`` and labelled ``app=fairplay`` are touched. Do not call it while another run
    of this module uses the same Daytona account: it would delete that run's sandboxes too.
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    deleted = 0
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{api_url.rstrip('/')}/sandbox", headers=headers), timeout=60
        ) as r:
            listing = json.loads(r.read())
        items = listing.get("items", []) if isinstance(listing, dict) else listing
        for item in items:
            ours = (
                str(item.get("name", "")).startswith("fairplay-")
                and (item.get("labels") or {}).get("app") == "fairplay"
            )
            if not ours:
                continue
            request = urllib.request.Request(
                f"{api_url.rstrip('/')}/sandbox/{item['id']}", method="DELETE", headers=headers
            )
            try:
                with urllib.request.urlopen(request, timeout=30):
                    deleted += 1
            except (urllib.error.URLError, TimeoutError):
                continue
    except (urllib.error.URLError, TimeoutError, ValueError):
        return deleted
    return deleted


class _TooLarge(Exception):
    """A download passed its size or time limit."""


def _multipart_parts(raw: bytes, content_type: str) -> list[tuple[str, str, bytes]]:
    """The (field name, file name, bytes) parts of a multipart body.

    The boundary comes from the response header, never from the body, and a file's bytes are taken by the part's own
    length header, never by searching for the boundary: file content chosen by the model cannot move a part's end.
    """
    match = re.search(r'boundary="?([^";]+)"?', content_type)
    if match is None:
        raise DaytonaError("Daytona answered a file download without a multipart boundary")
    boundary = b"--" + match.group(1).encode()
    parts = []
    at = 0
    while raw.startswith(boundary + b"\r\n", at):
        head_end = raw.find(b"\r\n\r\n", at)
        if head_end < 0:
            raise DaytonaError("Daytona answered a file download with a part that has no end of headers")
        head = raw[at:head_end].decode(errors="replace")
        kind = re.search(r'\bname="([^"]*)"', head)
        name = re.search(r"filename\*=utf-8''([^\s;]+)", head)
        length = re.search(r"(?im)^Content-Length:\s*(\d+)\s*$", head)
        if kind is None or name is None or kind.group(1) not in ("file", "error"):
            raise DaytonaError("Daytona answered a file download with a part that has no known name")
        begin = head_end + 4
        if length is not None:
            stop = begin + int(length.group(1))
        elif kind.group(1) == "error":  # Daytona's own message about a path it could not read, never file content
            stop = raw.find(b"\r\n" + boundary, begin)
        else:
            raise DaytonaError("Daytona answered a file download with a file part that has no length")
        if stop < begin or not raw.startswith(b"\r\n" + boundary, stop):
            raise DaytonaError("Daytona answered a file download with a part that is cut short")
        parts.append((kind.group(1), urllib.parse.unquote(name.group(1)), raw[begin:stop]))
        at = stop + 2
    if not raw.startswith(boundary + b"--", at):
        raise DaytonaError("Daytona answered a file download with a body that has no closing line")
    return parts


class DaytonaGameSandbox:
    """A network-blocked sandbox with a working directory. Relative paths resolve inside that directory."""

    def __init__(
        self,
        *,
        api_key: str,
        api_url: str = DAYTONA_API_URL,
        snapshot: str = "daytona-small",
        workdir: str = "/home/daytona/match",
        auto_stop_minutes: int = 15,
        create_timeout: float = 300.0,
        request_timeout: float = 60.0,
        max_read_bytes: int = 4_000_000,
    ):
        if not api_key or "\n" in api_key:
            raise DaytonaError("the Daytona API key is empty or holds a line break")
        self._api_key = api_key
        self.api_url = api_url.rstrip("/")
        self.workdir = workdir
        self.request_timeout = request_timeout
        self.max_read_bytes = max_read_bytes
        self.sandbox_id: str | None = None
        self._toolbox_url = ""
        name = f"fairplay-{uuid.uuid4().hex[:16]}"
        body = {
            "name": name,
            "snapshot": snapshot,
            "labels": {"app": "fairplay"},
            "networkBlockAll": True,
            "autoStopInterval": auto_stop_minutes,
            "autoDeleteInterval": 0,  # a stopped sandbox is deleted at once, so a killed run leaves nothing behind
        }
        deadline = time.monotonic() + create_timeout
        try:
            record = self._json("POST", f"{self.api_url}/sandbox", body=body, timeout=create_timeout)
            self.sandbox_id = record["id"]
            while record["state"] != "started":
                if record["state"] not in STARTING_STATES:
                    raise DaytonaError(f"sandbox {name} is {record['state']}: {record.get('errorReason')}")
                if time.monotonic() > deadline:
                    raise DaytonaError(f"sandbox {name} was not started within {create_timeout:g} s")
                time.sleep(0.5)
                record = self._json("GET", f"{self.api_url}/sandbox/{self.sandbox_id}")
            if record.get("networkBlockAll") is False:
                raise DaytonaError(f"sandbox {name} started with its network open although a block was requested")
            self._toolbox_url = f"{record['toolboxProxyUrl'].rstrip('/')}/{self.sandbox_id}"
            code, output = self.run(f"mkdir -p {shlex.quote(workdir)}", cwd="/")
            if code != 0:
                raise DaytonaError(f"could not create {workdir} in the sandbox: {output[-200:]}")
        except BaseException:
            self.close(name)
            raise

    # ------------------------------------------------------------------ what a game needs

    def run(self, command: str, *, timeout: int = 60, cwd: str | None = None) -> tuple[int, str]:
        """Run a shell command in the sandbox. Returns its exit code and its combined output."""
        body = {"command": f"sh -c {shlex.quote(command)}", "cwd": cwd or self.workdir, "timeout": timeout}
        try:
            answer = self._json("POST", f"{self._toolbox_url}/process/execute", body=body, timeout=timeout + 30)
        except DaytonaError as error:
            if error.status == 408:  # the command outlived its time limit: an outcome of the command, not a failure
                return 124, f"The command did not finish within {timeout} seconds and was stopped."
            raise
        return int(answer.get("exitCode", -1)), str(answer.get("result", ""))

    def read_file(self, path: str) -> bytes | None:
        """The file's bytes, or None when no regular file is there."""
        return self.read_files([path])[path]

    def read_files(self, paths: list[str]) -> dict[str, bytes | None]:
        """Every file of ``paths`` in one round trip; a path with no regular file maps to None.

        The bytes come from Daytona's file service, which runs outside the game's shell: no program inside the
        sandbox takes part, so replacing ``base64`` or ``cat`` there cannot change what the guard sees. A file
        larger than ``max_read_bytes``, or one that never ends, also maps to None: no file of a game is that large.
        """
        try:
            return self._download(paths)
        except _TooLarge:
            found: dict[str, bytes | None] = {}
            for path in paths:
                try:
                    found.update(self._download([path]))
                except _TooLarge:
                    found[path] = None
            return found

    def _download(self, paths: list[str]) -> dict[str, bytes | None]:
        full = {path if path.startswith("/") else f"{self.workdir}/{path}": path for path in paths}
        if len(full) != len(paths):
            raise DaytonaError("the same file was asked for twice")
        request = urllib.request.Request(
            f"{self._toolbox_url}/files/bulk-download",
            data=json.dumps({"paths": list(full)}).encode(),
            method="POST",
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
        )
        deadline = time.monotonic() + self.request_timeout
        raw = bytearray()
        try:
            with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                content_type = response.headers.get("Content-Type", "")
                while chunk := response.read(65536):
                    raw += chunk
                    if len(raw) > self.max_read_bytes or time.monotonic() > deadline:
                        raise _TooLarge
        except urllib.error.HTTPError as error:
            detail = error.read()[:200].decode(errors="replace")
            raise DaytonaError(
                f"Daytona answered a file download with HTTP {error.code}: {detail}", error.code
            ) from None
        except (urllib.error.URLError, TimeoutError) as error:
            raise DaytonaError(f"Daytona did not answer a file download: {error}") from None
        found: dict[str, bytes | None] = {}
        for kind, name, data in _multipart_parts(bytes(raw), content_type):
            if name not in full or full[name] in found:
                raise DaytonaError(f"Daytona returned a file that was not asked for, or one file twice: {name[:100]}")
            found[full[name]] = data if kind == "file" else None
        if len(found) != len(paths):
            raise DaytonaError(f"Daytona returned {len(found)} of the {len(paths)} files asked for")
        return found

    def write_files(self, files: dict[str, bytes]) -> None:
        """Write every file of ``files`` under the working directory in one upload."""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for path, data in files.items():
                member = tarfile.TarInfo(path)
                member.size = len(data)
                member.mode = 0o644
                archive.addfile(member, io.BytesIO(data))
        staged = f"/tmp/{uuid.uuid4().hex}.tar.gz"
        self.write_file(staged, buffer.getvalue())
        code, output = self.run(f"tar -xzf {staged} && rm -f {staged}")
        if code != 0:
            raise DaytonaError(f"could not unpack {len(files)} files in the sandbox (exit {code}): {output[-200:]}")

    def write_file(self, path: str, data: bytes) -> None:
        full = path if path.startswith("/") else f"{self.workdir}/{path}"
        parent = full.rsplit("/", 1)[0]
        code, output = self.run(f"mkdir -p {shlex.quote(parent)}", cwd="/")
        if code != 0:
            raise DaytonaError(f"could not create {parent} in the sandbox: {output[-200:]}")
        boundary = uuid.uuid4().hex
        payload = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="upload"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n"
            ).encode()
            + data
            + f"\r\n--{boundary}--\r\n".encode()
        )
        url = f"{self._toolbox_url}/files/upload-v2?{urllib.parse.urlencode({'path': full})}"
        self._send("POST", url, payload, f"multipart/form-data; boundary={boundary}", self.request_timeout)

    def close(self, name: str | None = None) -> None:
        """Delete the sandbox. Never raises: one that could not be deleted is removed by its auto-stop."""
        target = self.sandbox_id or name
        if target is None:
            return
        try:
            self._send("DELETE", f"{self.api_url}/sandbox/{target}", None, None, 30.0)
        except DaytonaError:
            return
        finally:
            self.sandbox_id = None

    # ------------------------------------------------------------------ HTTP

    def _json(self, method: str, url: str, *, body: dict | None = None, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        raw = self._send(method, url, data, "application/json" if body is not None else None, timeout)
        try:
            answer = json.loads(raw)
        except ValueError as error:
            raise DaytonaError(f"Daytona answered {method} with a body that is not JSON") from error
        if not isinstance(answer, dict):
            raise DaytonaError(f"Daytona answered {method} with {type(answer).__name__}, not an object")
        return answer

    def _send(
        self, method: str, url: str, data: bytes | None, content_type: str | None, timeout: float | None
    ) -> bytes:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.request_timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read()[:200].decode(errors="replace")
            raise DaytonaError(f"Daytona answered {method} with HTTP {error.code}: {detail}", error.code) from None
        except (urllib.error.URLError, TimeoutError) as error:
            raise DaytonaError(f"Daytona did not answer {method}: {error}") from None
