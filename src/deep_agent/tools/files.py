from pathlib import Path


class OutsideRootError(Exception):
    pass


class FileTooLargeError(Exception):
    pass


class VirtualFS:
    def __init__(self, *, files_root: Path, scratch_root: Path, max_read_bytes: int = 5_000_000):
        self.files_root = Path(files_root).resolve()
        self.scratch_root = Path(scratch_root).resolve()
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.max_read_bytes = max_read_bytes

    def _resolve(self, vpath: str, *, write: bool) -> Path:
        if vpath.startswith("/files/"):
            real = (self.files_root / vpath[len("/files/"):]).resolve()
            root = self.files_root
            if write:
                raise OutsideRootError("write not allowed under /files/")
        elif vpath.startswith("/scratch/"):
            real = (self.scratch_root / vpath[len("/scratch/"):]).resolve()
            root = self.scratch_root
        else:
            raise OutsideRootError(vpath)
        try:
            real.relative_to(root)
        except ValueError as e:
            raise OutsideRootError(vpath) from e
        return real

    def read_file(self, vpath: str) -> str:
        p = self._resolve(vpath, write=False)
        if not p.exists():
            raise FileNotFoundError(vpath)
        size = p.stat().st_size
        if size > self.max_read_bytes:
            raise FileTooLargeError(f"{vpath}: {size} > {self.max_read_bytes}")
        return p.read_text(errors="replace")

    def list_files(self, vpath: str = "/files/") -> list[str]:
        p = self._resolve(vpath, write=False)
        if not p.exists():
            return []
        prefix = vpath if vpath.endswith("/") else vpath + "/"
        return [f"{prefix}{c.name}" for c in sorted(p.iterdir()) if c.is_file()]

    def write_file(self, vpath: str, content: str) -> str:
        p = self._resolve(vpath, write=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return vpath
