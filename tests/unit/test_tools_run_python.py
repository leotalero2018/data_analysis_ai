from pathlib import Path
from deep_agent.tools.run_python import build_run_python, LazySandboxHandle
from deep_agent.sandbox.fake import FakeE2BSandbox


def test_run_python_creates_sandbox_lazily(tmp_path):
    created = []

    def factory():
        sb = FakeE2BSandbox(tmp_path)
        created.append(sb)
        return sb

    handle = LazySandboxHandle(factory)
    tool = build_run_python(handle)
    assert created == []

    out = tool("print(1+1)")
    assert created and len(created) == 1
    assert "2" in out["stdout"]

    out2 = tool("print(2+2)")
    assert len(created) == 1  # reused

    handle.close()
