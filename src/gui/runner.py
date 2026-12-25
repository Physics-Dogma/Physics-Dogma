"""Environment probing, command building, and subprocess management for the Streamlit GUI."""

from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .catalog import ExampleSpec, active_params, resolve_script


@dataclass(frozen=True)
class EnvInfo:
    """Detected runtime and GPU/backend capabilities."""

    python_version: str
    python_executable: str
    gl_available: bool
    gl_renderer: str
    taichi_gpu_available: bool
    warp_available: bool
    cpu_native_available: bool
    ffmpeg_available: bool
    warp_status: str = ""


def detect_environment() -> EnvInfo:
    """Safely probe available Python, GPU, rendering, native, and media tooling."""
    py_ver = sys.version.split()[0]
    py_exe = sys.executable

    gl_ok = False
    gl_renderer = "Unavailable"
    try:
        from src.rendering import gl_backend as gb

        gl_ok = bool(gb.gl_available())
        if gl_ok:
            ctx = gb.headless_context()
            vendor = ctx.info.get("GL_VENDOR", "")
            rend = ctx.info.get("GL_RENDERER", "")
            ver = ctx.info.get("GL_VERSION", "")
            gl_renderer = " | ".join(part for part in (vendor, rend, ver) if part) or "OpenGL OK"
        else:
            gl_renderer = str(gb._HEADLESS.get("error") or "No OpenGL 4.1+ context")
    except Exception as exc:  # pragma: no cover - defensive probe
        gl_renderer = f"Probe error: {exc}"

    taichi_gpu = False
    warp_ok = False
    warp_status = ""
    cpu_ok = False
    try:
        from src.native import backends, warp_util

        warp_ok = bool(backends.warp_available())
        if warp_ok:
            warp_status = warp_util.device_label()
        elif importlib.util.find_spec("warp") is None:
            warp_status = 'warp-lang is not installed (run `pip install -e ".[gpu]"`)'
        else:
            warp_status = f"no CUDA device {warp_util.device_name()!r} available for Warp"
        cpu_ok = bool(backends.cpu_available())
        taichi_gpu = bool(backends.taichi_gpu_available())
    except Exception as exc:  # pragma: no cover - defensive probe
        warp_status = f"Probe error: {exc}"

    ffmpeg_ok = shutil.which("ffmpeg") is not None

    return EnvInfo(
        python_version=py_ver,
        python_executable=py_exe,
        gl_available=gl_ok,
        gl_renderer=gl_renderer,
        taichi_gpu_available=taichi_gpu,
        warp_available=warp_ok,
        cpu_native_available=cpu_ok,
        ffmpeg_available=ffmpeg_ok,
        warp_status=warp_status,
    )


def build_command(
    example: ExampleSpec,
    values: dict[str, Any],
    extra_args: str = "",
    variant_id: str | None = None,
    python_executable: str = sys.executable,
    repo_root: Path | None = None,
) -> list[str]:
    """Build the exact subprocess argv for an example configuration."""
    script_rel, _ = resolve_script(example, variant_id)
    script_arg = str((repo_root / script_rel).resolve()) if repo_root is not None else script_rel
    cmd = [python_executable, script_arg]

    for spec in active_params(example, variant_id):
        key = spec.flag or spec.label
        val = values.get(key, spec.default)

        if spec.kind == "bool":
            if bool(val):
                cmd.append(spec.flag)
            continue

        if spec.kind == "text":
            text = str(val or "").strip()
            if not text:
                continue
            if spec.omit_if_default and text == str(spec.default or "").strip():
                continue
            if spec.flag:
                cmd.extend([spec.flag, text])
            else:
                cmd.extend(shlex.split(text))
            continue

        if spec.kind == "int":
            ival = int(val)
            if spec.omit_if_default and ival == int(spec.default):
                continue
            # Treat default == 0 on optional numeric limits as "use script default"
            if spec.default == 0 and ival == 0:
                continue
            cmd.extend([spec.flag, str(ival)])
            continue

        if spec.kind == "float":
            fval = float(val)
            if spec.omit_if_default and abs(fval - float(spec.default)) <= 1e-12:
                continue
            if float(spec.default) == 0.0 and fval == 0.0:
                continue
            cmd.extend([spec.flag, f"{fval:g}"])
            continue

        if spec.kind == "select":
            sval = str(val)
            if spec.omit_if_default and sval == str(spec.default):
                continue
            cmd.extend([spec.flag, sval])
            continue

    extra = (extra_args or "").strip()
    if extra:
        cmd.extend(shlex.split(extra))

    return cmd


def _format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(tok) for tok in cmd)


class SimRun:
    """Managed background subprocess for executing a simulator example."""

    def __init__(
        self,
        cmd: list[str],
        cwd: Path,
        example_id: str,
        label: str,
        output_dir: Path | None = None,
        max_buffer_lines: int = 2000,
    ) -> None:
        self.cmd = list(cmd)
        self.cmd_str = _format_cmd(self.cmd)
        self.cwd = cwd
        self.example_id = example_id
        self.label = label
        self.output_dir = output_dir
        self.started_at = time.monotonic()
        self.finished_at: float | None = None
        self.stopped_by_user = False

        self._lock = threading.Lock()
        self._lines: deque[str] = deque(maxlen=max_buffer_lines)
        self._pending_cr = False

        env = os.environ.copy()
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        env["PYTHONUNBUFFERED"] = "1"

        self._proc = subprocess.Popen(
            self.cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
        )

        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _append_line(self, text: str, overwrite: bool) -> None:
        with self._lock:
            if overwrite and self._lines:
                self._lines[-1] = text
            else:
                self._lines.append(text)

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        buf = bytearray()
        overwrite = False
        try:
            while True:
                chunk = self._proc.stdout.read(4096)
                if not chunk:
                    break
                for byte in chunk:
                    if byte == ord("\r"):
                        line = buf.decode("utf-8", errors="replace")
                        if line or not overwrite:
                            self._append_line(line, overwrite=overwrite)
                        buf.clear()
                        overwrite = True
                    elif byte == ord("\n"):
                        line = buf.decode("utf-8", errors="replace")
                        self._append_line(line, overwrite=overwrite)
                        buf.clear()
                        overwrite = False
                    else:
                        buf.append(byte)
            if buf:
                self._append_line(buf.decode("utf-8", errors="replace"), overwrite=overwrite)
        finally:
            self._proc.wait()
            with self._lock:
                if self.finished_at is None:
                    self.finished_at = time.monotonic()

    @property
    def returncode(self) -> int | None:
        rc = self._proc.poll()
        if rc is not None:
            with self._lock:
                if self.finished_at is None:
                    self.finished_at = time.monotonic()
        return rc

    @property
    def is_running(self) -> bool:
        return self.returncode is None

    @property
    def status(self) -> str:
        rc = self.returncode
        if rc is None:
            return "running"
        if self.stopped_by_user:
            return "stopped"
        return "completed" if rc == 0 else "failed"

    @property
    def elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)

    def log_text(self, max_lines: int = 400) -> str:
        with self._lock:
            items = list(self._lines)[-max_lines:]
        return "\n".join(items)

    def stop(self, timeout_s: float = 3.0) -> None:
        """Terminate the entire process group cleanly."""
        if self.returncode is not None:
            return
        self.stopped_by_user = True
        try:
            pgid = os.getpgid(self._proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception:
            self._proc.terminate()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                break
            time.sleep(0.05)

        if self._proc.poll() is None:
            try:
                pgid = os.getpgid(self._proc.pid)
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                self._proc.kill()
        with self._lock:
            if self.finished_at is None:
                self.finished_at = time.monotonic()
