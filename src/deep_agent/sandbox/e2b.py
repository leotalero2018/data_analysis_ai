from __future__ import annotations
from pathlib import Path
from e2b_code_interpreter import Sandbox
from deep_agent.config import get_settings


class E2BSandbox:
    """Adapter over e2b_code_interpreter.Sandbox matching SandboxProtocol."""

    def __init__(self):
        self._sb = Sandbox.create(api_key=get_settings().e2b_api_key)
        # ensure /data and /out exist
        self._sb.commands.run("mkdir -p /data /out")

    def run_python(self, code: str, timeout: int | None = 60) -> dict:
        exec_ = self._sb.run_code(code, timeout=timeout or 60)
        stdout = "".join(exec_.logs.stdout)
        stderr = "".join(exec_.logs.stderr)
        if exec_.error is not None:
            stderr += f"\n{exec_.error.name}: {exec_.error.value}\n{exec_.error.traceback}"
            exit_code = 1
        else:
            exit_code = 0
        return {"exit_code": exit_code, "stdout": stdout, "stderr": stderr, "timed_out": False}

    def upload(self, local_path: str, sandbox_path: str) -> None:
        if not sandbox_path.startswith("/data/"):
            raise ValueError("uploads must target /data/")
        with open(local_path, "rb") as f:
            self._sb.files.write(sandbox_path, f.read())

    def collect_outputs(self) -> list[dict]:
        out: list[dict] = []
        try:
            for entry in self._sb.files.list("/out"):
                if entry.type == "file":
                    out.append({"name": entry.name, "path": f"/out/{entry.name}", "size": entry.size or 0})
        except Exception:
            pass
        return out

    def read_output(self, sandbox_path: str) -> bytes:
        return self._sb.files.read(sandbox_path, format="bytes")

    def close(self) -> None:
        try:
            self._sb.kill()
        except Exception:
            pass
