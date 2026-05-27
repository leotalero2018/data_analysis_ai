import os
import uuid
from pathlib import Path
from deep_agent.config import get_settings


class UploadTooLargeError(ValueError):
    """File exceeds MAX_FILE_MB."""


class TooManyFilesError(ValueError):
    """Conversation already has MAX_FILES_PER_CONV files."""


def _root() -> Path:
    p = Path(get_settings().files_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def file_path(conversation_id: uuid.UUID, file_id: uuid.UUID, filename: str) -> str:
    safe = filename.replace("/", "_")
    return str(_root() / str(conversation_id) / f"{file_id}__{safe}")


def save_file(conversation_id: uuid.UUID, file_id: uuid.UUID, filename: str, data: bytes) -> str:
    path = Path(file_path(conversation_id, file_id, filename))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def sidecar_path(storage_path: str, new_ext: str) -> str:
    base, _ = os.path.splitext(storage_path)
    if not new_ext.startswith("."):
        new_ext = "." + new_ext
    return base + new_ext


def list_conversation_files(conversation_id: uuid.UUID) -> list[str]:
    d = _root() / str(conversation_id)
    if not d.exists():
        return []
    return [str(p) for p in sorted(d.iterdir()) if p.is_file() and not p.name.endswith((".txt", ".meta.json"))]


def enforce_upload_size(size_bytes: int) -> None:
    """Raise UploadTooLargeError if size exceeds the configured MAX_FILE_MB."""
    cap_bytes = get_settings().max_file_mb * 1024 * 1024
    if size_bytes > cap_bytes:
        raise UploadTooLargeError(
            f"file size {size_bytes} bytes exceeds cap {cap_bytes} "
            f"({get_settings().max_file_mb} MB)"
        )


def enforce_per_conversation_count(*, current_count: int) -> None:
    """Raise TooManyFilesError if the conversation is already at MAX_FILES_PER_CONV."""
    cap = get_settings().max_files_per_conv
    if current_count >= cap:
        raise TooManyFilesError(
            f"conversation already has {current_count} files; cap is {cap}"
        )
