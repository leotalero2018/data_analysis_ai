import uuid
import pytest
from pathlib import Path
from deep_agent.storage.files import (
    save_file, file_path, sidecar_path,
    enforce_upload_size, enforce_per_conversation_count,
    UploadTooLargeError, TooManyFilesError,
)


def _reset_settings():
    import deep_agent.config as cfg
    cfg._settings = None


def test_save_file_writes_to_conversation_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FILES_DIR", str(tmp_path))
    _reset_settings()
    conv_id = uuid.uuid4()
    file_id = uuid.uuid4()
    path = save_file(conv_id, file_id, "sales.csv", b"a,b\n1,2\n")
    assert Path(path).exists()
    assert Path(path).read_bytes() == b"a,b\n1,2\n"
    assert str(conv_id) in path
    assert str(file_id) in path


def test_sidecar_path_replaces_extension(tmp_path):
    p = sidecar_path("/x/abc__doc.pdf", ".txt")
    assert p == "/x/abc__doc.txt"


def test_enforce_upload_size_rejects_over_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILE_MB", "1")
    _reset_settings()
    with pytest.raises(UploadTooLargeError):
        enforce_upload_size(2 * 1024 * 1024)


def test_enforce_upload_size_accepts_under_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILE_MB", "1")
    _reset_settings()
    enforce_upload_size(500 * 1024)


def test_enforce_per_conversation_count_rejects_at_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILES_PER_CONV", "3")
    _reset_settings()
    with pytest.raises(TooManyFilesError):
        enforce_per_conversation_count(current_count=3)


def test_enforce_per_conversation_count_accepts_under_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILES_PER_CONV", "3")
    _reset_settings()
    enforce_per_conversation_count(current_count=2)
