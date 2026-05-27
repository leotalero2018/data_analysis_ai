import pytest
from deep_agent.tools.files import VirtualFS, FileTooLargeError, OutsideRootError


def test_read_file_returns_text(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello")
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    assert vfs.read_file("/files/a.txt") == "hello"


def test_read_file_rejects_outside(tmp_path):
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    with pytest.raises(OutsideRootError):
        vfs.read_file("/etc/passwd")


def test_list_files(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.csv").write_text("y")
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    listing = vfs.list_files("/files/")
    assert sorted(listing) == ["/files/a.txt", "/files/b.csv"]


def test_write_file_only_in_scratch(tmp_path):
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    vfs.write_file("/scratch/out.md", "report")
    assert (tmp_path / "scratch" / "out.md").read_text() == "report"
    with pytest.raises(OutsideRootError):
        vfs.write_file("/files/x.txt", "nope")


def test_read_file_rejects_too_large(tmp_path):
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * (2_000_001))
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch", max_read_bytes=2_000_000)
    with pytest.raises(FileTooLargeError):
        vfs.read_file("/files/big.txt")
