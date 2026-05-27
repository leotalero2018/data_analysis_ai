from __future__ import annotations
import os
import re
from pathlib import Path
from functools import lru_cache


class SkillNotFoundError(Exception):
    pass


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _skills_dir() -> Path:
    env = os.getenv("SKILLS_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "skills"


def _parse(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta_block = m.group(1)
    body = text[m.end():]
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    return meta, body


@lru_cache(maxsize=1)
def _load_all() -> dict[str, dict]:
    out: dict[str, dict] = {}
    d = _skills_dir()
    if not d.exists():
        return out
    for path in sorted(d.glob("*.md")):
        text = path.read_text()
        meta, body = _parse(text)
        name = meta.get("name") or path.stem
        out[name] = {
            "name": name,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "body": body,
        }
    return out


def list_skills() -> list[dict]:
    return [
        {"name": s["name"], "description": s["description"], "when_to_use": s["when_to_use"]}
        for s in _load_all().values()
    ]


def load_skill(name: str) -> str:
    skills = _load_all()
    if name not in skills:
        raise SkillNotFoundError(name)
    return skills[name]["body"]


def reload_skills() -> None:
    _load_all.cache_clear()
