import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SIDECAR_RUN = REPO_ROOT / "scripts" / "sidecar_run.sh"


def _write_fake_python(
    path: Path,
    *,
    stay_alive: bool,
    serve_health: bool = False,
    health_in_descendant: bool = False,
    health_status: int = 200,
) -> None:
    if serve_health:
        server_source = "\n".join(
            [
                "import http.server",
                "import os",
                "import socket",
                "class Handler(http.server.BaseHTTPRequestHandler):",
                "    def do_GET(self):",
                "        if self.path != '/health':",
                "            self.send_response(404)",
                "            self.end_headers()",
                "            return",
                f"        self.send_response({health_status})",
                "        self.end_headers()",
                "        self.wfile.write(b'{}')",
                "    def log_message(self, format, *args):",
                "        return",
                "class Server(http.server.HTTPServer):",
                "    address_family = socket.AF_INET6 if ':' in os.environ.get('API_HOST', '') else socket.AF_INET",
                "Server((os.environ.get('API_HOST', '127.0.0.1'), int(os.environ['API_PORT'])), Handler).serve_forever()",
            ]
        )
        body = [
            f"#!{sys.executable}",
            "import os",
            "import pathlib",
            "import sys",
            "import time",
            "pathlib.Path(os.environ['FAKE_ARGS_FILE']).write_text(' '.join(sys.argv[1:]) + '\\n')",
            "pathlib.Path(os.environ['FAKE_PID_FILE']).write_text(str(os.getpid()) + '\\n')",
            "time.sleep(float(os.environ.get('FAKE_STARTUP_DELAY_SECS', '0')))",
        ]
        if health_in_descendant:
            body.extend(
                [
                    "import subprocess",
                    f"server_source = {server_source!r}",
                    "child = subprocess.Popen([sys.executable, '-c', server_source])",
                    "pathlib.Path(os.environ['FAKE_DESCENDANT_PID_FILE']).write_text(str(child.pid) + '\\n')",
                    "raise SystemExit(child.wait())",
                ]
            )
        else:
            body.extend(server_source.splitlines())
        path.write_text("\n".join(body) + "\n", encoding="utf-8")
        path.chmod(0o755)
        return

    body = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "printf '%s\\n' \"$*\" > \"$FAKE_ARGS_FILE\"",
        "if [[ -n \"${FAKE_PID_FILE:-}\" ]]; then printf '%s\\n' \"$$\" > \"$FAKE_PID_FILE\"; fi",
        "if [[ -n \"${FAKE_DESCENDANT_PID_FILE:-}\" ]]; then sleep 60 & printf '%s\\n' \"$!\" > \"$FAKE_DESCENDANT_PID_FILE\"; fi",
    ]
    if stay_alive:
        body.extend(
            [
                "trap 'exit 0' TERM INT",
                "while :; do sleep 1; done",
            ]
        )
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    path.chmod(0o755)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(predicate, *, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _free_ipv6_port() -> int:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
            return int(sock.getsockname()[1])
    except OSError as exc:
        pytest.skip(f"IPv6 loopback unavailable: {exc}")



def _stop_test_process(pid: int) -> None:
    if not _pid_exists(pid):
        return
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    try:
        if pgid == pid:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    if _wait_until(lambda: not _pid_exists(pid), timeout=2.0):
        return
    try:
        if pgid == pid:
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    assert _wait_until(lambda: not _pid_exists(pid), timeout=2.0)


def _run_sidecar_launcher(
    args: list[str],
    env: dict[str, str],
    *,
    timeout: float,
    port_retries: int = 3,
) -> subprocess.CompletedProcess[str]:
    run_env = env.copy()
    command = [str(SIDECAR_RUN), *args]
    for attempt in range(port_retries):
        pid_file_value = run_env.get("SIDECAR_PID_FILE")
        pid_file = Path(pid_file_value) if pid_file_value else None
        initial_pid_contents = None
        if pid_file is not None and pid_file.exists():
            initial_pid_contents = pid_file.read_text(encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
            if pid_file is not None and pid_file.exists():
                current_pid_contents = pid_file.read_text(encoding="utf-8")
                if current_pid_contents != initial_pid_contents:
                    try:
                        sidecar_pid = int(current_pid_contents.strip())
                        if os.getpgid(sidecar_pid) == sidecar_pid:
                            _stop_test_process(sidecar_pid)
                    except (ProcessLookupError, ValueError):
                        pass
            raise
        completed = subprocess.CompletedProcess(
            command,
            process.returncode,
            stdout,
            stderr,
        )
        port_collision = (
            completed.returncode != 0
            and "port " in completed.stderr.lower()
            and "already owned" in completed.stderr.lower()
        )
        if not port_collision or attempt + 1 >= port_retries:
            return completed
        run_env["API_PORT"] = str(_free_port())
    raise AssertionError("unreachable launcher retry state")


def test_detach_returns_after_exact_child_health_is_ready(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    pid_file = tmp_path / "sidecar.pid"
    log_dir = tmp_path / "logs"
    api_port = _free_port()
    _write_fake_python(fake_python, stay_alive=True, serve_health=True)

    env = os.environ.copy()
    env.update(
        {
            "API_PORT": str(api_port),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_LOG_DIR": str(log_dir),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "5",
        }
    )
    process = subprocess.Popen(
        [str(SIDECAR_RUN), "--detach"],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    child_pid = None
    try:
        assert process.wait(timeout=5) == 0
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _pid_exists(child_pid)
        assert _wait_until(args_file.exists)
        assert args_file.read_text(encoding="utf-8").strip() == (
            "-m src.api.fastapi_server"
        )
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        elif child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    if child_pid is not None:
        assert _wait_until(lambda: not _pid_exists(child_pid), timeout=5.0)


def test_detach_readiness_supports_ipv6_loopback(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    pid_file = tmp_path / "sidecar.pid"
    _write_fake_python(fake_python, stay_alive=True, serve_health=True)
    env = os.environ.copy()
    env.update(
        {
            "API_HOST": "::1",
            "API_PORT": str(_free_ipv6_port()),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_LOG_DIR": str(tmp_path / "logs"),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "5",
        }
    )
    sidecar_pid = None
    try:
        completed = _run_sidecar_launcher(["--detach"], env, timeout=8)
        assert completed.returncode == 0, completed.stderr
        sidecar_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert "health=http://[::1]:" in completed.stdout
        assert _pid_exists(sidecar_pid)
    finally:
        if sidecar_pid is not None:
            _stop_test_process(sidecar_pid)


def test_detach_accepts_health_listener_from_owned_descendant_group(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    descendant_pid_file = tmp_path / "descendant.pid"
    pid_file = tmp_path / "sidecar.pid"
    api_port = _free_port()
    _write_fake_python(
        fake_python,
        stay_alive=True,
        serve_health=True,
        health_in_descendant=True,
    )

    env = os.environ.copy()
    env.update(
        {
            "API_PORT": str(api_port),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "FAKE_DESCENDANT_PID_FILE": str(descendant_pid_file),
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_LOG_DIR": str(tmp_path / "logs"),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "2",
        }
    )
    leader_pid = None
    descendant_pid = None
    try:
        completed = _run_sidecar_launcher(["--detach"], env, timeout=6)
        assert _wait_until(fake_pid_file.exists)
        assert _wait_until(descendant_pid_file.exists)
        leader_pid = int(fake_pid_file.read_text(encoding="utf-8").strip())
        descendant_pid = int(descendant_pid_file.read_text(encoding="utf-8").strip())
        assert completed.returncode == 0, completed.stderr
        assert int(pid_file.read_text(encoding="utf-8").strip()) == leader_pid
        assert os.getpgid(leader_pid) == leader_pid
        assert os.getpgid(descendant_pid) == leader_pid
    finally:
        if leader_pid is not None:
            _stop_test_process(leader_pid)
        if descendant_pid is not None:
            _stop_test_process(descendant_pid)


def test_interrupted_detach_cleans_owned_sidecar_group(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    pid_file = tmp_path / "sidecar.pid"
    launch_lock_dir = Path(f"{pid_file}.launch.lock")
    api_port = _free_port()
    _write_fake_python(fake_python, stay_alive=True, serve_health=True)

    env = os.environ.copy()
    env.update(
        {
            "API_PORT": str(api_port),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "FAKE_STARTUP_DELAY_SECS": "5",
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_LOG_DIR": str(tmp_path / "logs"),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "10",
        }
    )
    launcher = subprocess.Popen(
        [str(SIDECAR_RUN), "--detach"],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    sidecar_pid = None
    try:
        assert _wait_until(pid_file.exists)
        assert _wait_until(fake_pid_file.exists)
        sidecar_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert os.getpgid(sidecar_pid) == sidecar_pid
        os.killpg(launcher.pid, signal.SIGTERM)
        launcher.wait(timeout=8)
        assert _wait_until(lambda: not _pid_exists(sidecar_pid), timeout=5.0)
        assert not pid_file.exists()
        assert _wait_until(lambda: not launch_lock_dir.exists(), timeout=5.0)
    finally:
        if launcher.poll() is None:
            os.killpg(launcher.pid, signal.SIGKILL)
            launcher.wait(timeout=5)
        if sidecar_pid is not None:
            _stop_test_process(sidecar_pid)


def test_health_url_override_cannot_redirect_readiness(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    pid_file = tmp_path / "sidecar.pid"
    api_port = _free_port()
    _write_fake_python(
        fake_python,
        stay_alive=True,
        serve_health=True,
        health_status=503,
    )

    env = os.environ.copy()
    env.update(
        {
            "API_PORT": str(api_port),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_HEALTH_URL": "file:///dev/null",
            "SIDECAR_LOG_DIR": str(tmp_path / "logs"),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "2",
        }
    )
    sidecar_pid = None
    try:
        completed = _run_sidecar_launcher(["--detach"], env, timeout=6)
        if pid_file.exists():
            sidecar_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert completed.returncode != 0
        assert "SIDECAR_HEALTH_URL" in completed.stderr
        assert not pid_file.exists()
    finally:
        if sidecar_pid is not None:
            _stop_test_process(sidecar_pid)


def test_stale_unrelated_pid_file_does_not_block_or_signal_process(
    tmp_path: Path,
):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    pid_file = tmp_path / "sidecar.pid"
    api_port = _free_port()
    _write_fake_python(fake_python, stay_alive=True, serve_health=True)
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    pid_file.write_text(f"{unrelated.pid}\n", encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "API_PORT": str(api_port),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_LOG_DIR": str(tmp_path / "logs"),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "5",
        }
    )
    sidecar_pid = None
    try:
        completed = _run_sidecar_launcher(["--detach"], env, timeout=8)
        recorded_pid = int(pid_file.read_text(encoding="utf-8").strip())
        if recorded_pid != unrelated.pid:
            sidecar_pid = recorded_pid
        assert completed.returncode == 0, completed.stderr
        assert sidecar_pid is not None
        assert unrelated.poll() is None
    finally:
        if sidecar_pid is not None:
            _stop_test_process(sidecar_pid)
        if unrelated.poll() is None:
            unrelated.terminate()
        unrelated.wait(timeout=5)


def test_detach_readiness_timeout_kills_child_and_removes_pid_file(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    descendant_pid_file = tmp_path / "descendant.pid"
    pid_file = tmp_path / "sidecar.pid"
    api_port = _free_port()
    _write_fake_python(fake_python, stay_alive=True)

    env = os.environ.copy()
    env.update(
        {
            "API_PORT": str(api_port),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "FAKE_DESCENDANT_PID_FILE": str(descendant_pid_file),
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_LOG_DIR": str(tmp_path / "logs"),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "1",
        }
    )
    child_pid = None
    descendant_pid = None
    try:
        completed = _run_sidecar_launcher(["--detach"], env, timeout=5)
        assert _wait_until(fake_pid_file.exists)
        assert _wait_until(descendant_pid_file.exists)
        child_pid = int(fake_pid_file.read_text(encoding="utf-8").strip())
        descendant_pid = int(descendant_pid_file.read_text(encoding="utf-8").strip())
        assert completed.returncode != 0
        assert "did not become ready" in completed.stderr.lower()
        assert not pid_file.exists()
        assert _wait_until(lambda: not _pid_exists(child_pid), timeout=5.0)
        assert _wait_until(lambda: not _pid_exists(descendant_pid), timeout=5.0)
    finally:
        if child_pid is not None and _pid_exists(child_pid):
            os.kill(child_pid, signal.SIGKILL)
        if descendant_pid is not None and _pid_exists(descendant_pid):
            os.kill(descendant_pid, signal.SIGKILL)


def test_concurrent_detach_launch_is_rejected_by_atomic_lock(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake_pid_file = tmp_path / "fake.pid"
    pid_file = tmp_path / "sidecar.pid"
    launch_lock_dir = Path(f"{pid_file}.launch.lock")
    api_port = _free_port()
    _write_fake_python(fake_python, stay_alive=True, serve_health=True)

    env = os.environ.copy()
    env.update(
        {
            "API_PORT": str(api_port),
            "FAKE_ARGS_FILE": str(args_file),
            "FAKE_PID_FILE": str(fake_pid_file),
            "FAKE_STARTUP_DELAY_SECS": "3",
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_LOG_DIR": str(tmp_path / "logs"),
            "SIDECAR_PID_FILE": str(pid_file),
            "SIDECAR_PYTHON_BIN": str(fake_python),
            "SIDECAR_READY_TIMEOUT_SECS": "10",
        }
    )
    launchers: list[subprocess.Popen[str]] = []
    try:
        first = subprocess.Popen(
            [str(SIDECAR_RUN), "--detach"],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        launchers.append(first)
        assert _wait_until(fake_pid_file.exists)
        assert launch_lock_dir.is_dir()

        second = subprocess.Popen(
            [str(SIDECAR_RUN), "--detach"],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        launchers.append(second)
        assert second.wait(timeout=2) != 0
        assert second.stderr is not None
        assert "launch already in progress" in second.stderr.read().lower()
    finally:
        for launcher in reversed(launchers):
            try:
                os.killpg(launcher.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                launcher.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(launcher.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                launcher.wait(timeout=5)
    assert _wait_until(lambda: not launch_lock_dir.exists(), timeout=5.0)


def test_unknown_argument_is_rejected_before_python_launch(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    _write_fake_python(fake_python, stay_alive=False)

    env = os.environ.copy()
    env.update(
        {
            "FAKE_ARGS_FILE": str(args_file),
            "SIDECAR_BOOTSTRAP_VENV": "false",
            "SIDECAR_PYTHON_BIN": str(fake_python),
        }
    )
    completed = _run_sidecar_launcher(
        ["--not-a-real-option"],
        env,
        timeout=5,
        port_retries=1,
    )

    assert completed.returncode == 2
    assert "unknown argument" in completed.stderr.lower()
    assert not args_file.exists()
