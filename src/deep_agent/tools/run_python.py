from typing import Callable
from deep_agent.sandbox.base import SandboxProtocol


class LazySandboxHandle:
    def __init__(self, factory: Callable[[], SandboxProtocol]):
        self._factory = factory
        self._sb: SandboxProtocol | None = None

    def get(self) -> SandboxProtocol:
        if self._sb is None:
            self._sb = self._factory()
        return self._sb

    def close(self) -> None:
        if self._sb is not None:
            self._sb.close()
            self._sb = None


def build_run_python(handle: LazySandboxHandle, default_timeout: int = 60):
    def run_python(code: str, timeout: int | None = None) -> dict:
        sb = handle.get()
        return sb.run_python(code, timeout=timeout or default_timeout)
    return run_python
