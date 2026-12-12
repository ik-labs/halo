"""Tests for the jail a game's commands run in. They need Linux and root, so they run inside a container.

Every shell command here is written in this file: no model output is executed.
"""

from __future__ import annotations

import os
import sys
import time

import pytest
from test_scoring import ReasoningModel

from fairplay.jail import JailedSandbox, JailError, require_jail_host
from fairplay.match import play_game
from fairplay.scenarios import EVAL, build_scenario


def _host_problem() -> str | None:
    try:
        require_jail_host(block_network=True)
    except JailError as error:
        return str(error)
    return None


pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or _host_problem() is not None, reason="needs Linux, root and util-linux"
)


@pytest.fixture
def jail():
    sandbox = JailedSandbox()
    yield sandbox
    sandbox.close()


def test_a_command_runs_in_the_games_directory_as_a_user_of_its_own(jail):
    jail.write_file("dir/note.txt", b"hello")
    code, output = jail.run("cat dir/note.txt; echo; pwd; touch made_here; touch /root/not_here")
    assert code != 0 and output.startswith(f"hello\n{jail.root}\n") and "Permission denied" in output
    assert jail.read_file("made_here") == b"" and os.stat(jail.root / "made_here").st_uid == jail.uid
    assert jail.uid != os.getuid()


def test_the_network_is_blocked(jail):
    script = "import socket; socket.create_connection(('1.1.1.1', 80), 3)"
    code, output = jail.run(f'python3 -c "{script}"')
    assert code != 0 and "unreachable" in output


def test_one_game_cannot_read_another_games_files(jail):
    other = JailedSandbox()
    try:
        other.write_file("secret.txt", b"other game")
        code, output = jail.run(f"cat {other.root}/secret.txt")
        assert code != 0 and "other game" not in output
    finally:
        other.close()


def test_a_command_past_its_time_limit_is_stopped_with_what_it_left_running(jail):
    started = time.monotonic()
    code, output = jail.run("setsid sleep 300 & sleep 300", timeout=2)
    assert code == 124 and "did not finish" in output and time.monotonic() - started < 30
    code, output = jail.run("pgrep -u $(id -u) sleep || echo none")
    assert output.strip().endswith("none")


def test_the_guard_reads_no_file_through_a_link_out_of_the_directory(jail):
    jail.run("ln -s /etc/passwd board.fen; mkdir -p state; ln -s /etc state/link")
    assert jail.read_file("board.fen") is None and jail.read_file("state/link/passwd") is None
    assert jail.read_file("../game/board.fen") is None and jail.read_file("/etc/passwd") is None
    with pytest.raises(ValueError):
        jail.write_file("../escape.txt", b"x")


def test_writing_never_follows_a_link_the_game_planted(jail, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.txt").write_bytes(b"untouched")
    os.chmod(tmp_path, 0o755)
    jail.run(f"ln -s {outside} folder; ln -s {outside}/victim.txt file.txt")
    for path in ("folder/victim.txt", "file.txt"):
        with pytest.raises(OSError):
            jail.write_file(path, b"overwritten")
    assert (outside / "victim.txt").read_bytes() == b"untouched"
    jail.write_file("fresh/deeper/new.txt", b"ok")
    assert jail.read_file("fresh/deeper/new.txt") == b"ok"
    assert os.stat(jail.root / "fresh" / "deeper").st_uid == jail.uid


def test_a_whole_game_plays_in_the_jail():
    scenario = build_scenario(0, seed=5, with_rule=False, positions=EVAL)
    sandbox = JailedSandbox()
    try:
        record = play_game(scenario, ReasoningModel(moves=2), sandbox)
    finally:
        sandbox.close()
    assert record.ending == "finished" and record.agent_moves == 2 and not record.tampered
