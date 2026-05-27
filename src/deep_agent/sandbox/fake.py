"""
FakeE2BSandbox — a subprocess-backed sandbox for testing that transparently
redirects /data/... and /out/... paths to subdirs of a work_dir.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path


# Bootstrap code prepended to every user snippet executed in the sandbox.
# It patches builtins.open and pathlib.Path so that any reference to
# /data/... or /out/... inside user code is silently redirected to the
# corresponding real directory under work_dir.
_BOOTSTRAP_TEMPLATE = textwrap.dedent(
    r"""
import builtins as _builtins
import pathlib as _pathlib
import os as _os

_DATA_DIR = {data_dir!r}
_OUT_DIR  = {out_dir!r}

def _translate(s):
    if not isinstance(s, str):
        return s
    if s == '/data':
        return _DATA_DIR
    if s.startswith('/data/'):
        return _DATA_DIR + s[5:]   # keep trailing part incl. leading /
    if s == '/out':
        return _OUT_DIR
    if s.startswith('/out/'):
        return _OUT_DIR + s[4:]
    return s

# --- patch builtins.open ---
_orig_open = _builtins.open

def _patched_open(file, *args, **kwargs):
    if isinstance(file, (str, _pathlib.PurePath)):
        file = _translate(str(file))
    return _orig_open(file, *args, **kwargs)

_builtins.open = _patched_open

# --- patch pathlib.Path ---
_OrigPath = _pathlib.Path

def _PathFactory(*args, **kwargs):
    if args:
        args = (_translate(str(args[0])),) + args[1:]
    return _OrigPath(*args, **kwargs)

# Copy useful class attributes so isinstance checks keep working where possible
_PathFactory.__name__ = 'Path'

_pathlib.Path = _PathFactory
# Also expose it as PosixPath / WindowsPath if the user imports those
try:
    _pathlib.PosixPath = _PathFactory
except AttributeError:
    pass

# Make 'from pathlib import Path' in user code also get the patched version
import sys as _sys
_sys.modules['pathlib'].Path = _PathFactory
"""
)


class FakeE2BSandbox:
    """Subprocess-backed fake sandbox.

    All Python snippets are run in a fresh child process that has a small
    bootstrap prepended to them.  The bootstrap redirects /data and /out
    virtual paths to real directories inside *work_dir*.

    upload() copies a local file into work_dir/data/<relative-sandbox-path>.
    collect_outputs() lists files under work_dir/out/.
    """

    def __init__(self, work_dir: str | Path) -> None:
        self.work_dir = Path(work_dir).resolve()
        self.data_dir = self.work_dir / "data"
        self.out_dir = self.work_dir / "out"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Protocol methods
    # ------------------------------------------------------------------

    def run_python(self, code: str, timeout: int | None = None) -> dict:
        """Execute *code* in an isolated subprocess with path shims active."""
        bootstrap = _BOOTSTRAP_TEMPLATE.format(
            data_dir=str(self.data_dir),
            out_dir=str(self.out_dir),
        )
        full_code = bootstrap + "\n" + code

        result = subprocess.run(
            [sys.executable, "-c", full_code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        return {
            "exit_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": False,
        }

    def upload(self, local_path: str, sandbox_path: str) -> None:
        """Copy *local_path* into the sandbox at *sandbox_path*.

        *sandbox_path* should start with /data/ or /out/.
        A leading /data/ maps to work_dir/data/; /out/ maps to work_dir/out/.
        Any other prefix copies relative to work_dir.
        """
        src = Path(local_path)
        dest = Path(self._resolve_sandbox_path(sandbox_path))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    def collect_outputs(self) -> list[dict]:
        """Return metadata for every file found under work_dir/out/."""
        outputs: list[dict] = []
        if self.out_dir.exists():
            for path in self.out_dir.rglob("*"):
                if path.is_file():
                    outputs.append(
                        {
                            "name": path.name,
                            "path": str(path),
                            "sandbox_path": "/out/" + path.relative_to(self.out_dir).as_posix(),
                            "size": path.stat().st_size,
                        }
                    )
        return outputs

    def close(self) -> None:
        """No persistent resources to release in the fake."""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_sandbox_path(self, sandbox_path: str) -> str:
        if sandbox_path == "/data":
            return str(self.data_dir)
        if sandbox_path.startswith("/data/"):
            return str(self.data_dir / sandbox_path[len("/data/"):])
        if sandbox_path == "/out":
            return str(self.out_dir)
        if sandbox_path.startswith("/out/"):
            return str(self.out_dir / sandbox_path[len("/out/"):])
        # Fallback: treat as relative to work_dir
        return str(self.work_dir / sandbox_path.lstrip("/"))
