from pathlib import Path
from deep_agent.sandbox.fake import FakeE2BSandbox


def test_run_python_returns_stdout(tmp_path):
    sb = FakeE2BSandbox(work_dir=tmp_path)
    res = sb.run_python("print(2+2)")
    assert res["exit_code"] == 0
    assert "4" in res["stdout"]
    assert res["stderr"] == ""
    sb.close()


def test_run_python_captures_error(tmp_path):
    sb = FakeE2BSandbox(work_dir=tmp_path)
    res = sb.run_python("raise ValueError('boom')")
    assert res["exit_code"] != 0
    assert "ValueError" in res["stderr"]
    sb.close()


def test_upload_and_read(tmp_path):
    src = tmp_path / "in.csv"
    src.write_text("a,b\n1,2\n")
    sb = FakeE2BSandbox(work_dir=tmp_path / "sb")
    sb.upload(str(src), "/data/in.csv")
    res = sb.run_python("import pandas as pd; print(pd.read_csv('/data/in.csv').shape)")
    assert res["exit_code"] == 0
    assert "(1, 2)" in res["stdout"]
    sb.close()


def test_outputs_collected(tmp_path):
    sb = FakeE2BSandbox(work_dir=tmp_path / "sb")
    sb.run_python("from pathlib import Path; Path('/out').mkdir(exist_ok=True); Path('/out/x.txt').write_text('hi')")
    outs = sb.collect_outputs()
    assert any(o["name"] == "x.txt" for o in outs)
    sb.close()
