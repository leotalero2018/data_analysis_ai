from deep_agent.skills.registry import list_skills, load_skill, SkillNotFoundError


def list_skills_tool() -> list[dict]:
    """Return name/description/when_to_use for every skill. Cheap, safe to call any time."""
    return list_skills()


def load_skill_tool(name: str) -> str | dict:
    """Return the markdown body for a skill, or an error envelope if not found."""
    try:
        return load_skill(name)
    except SkillNotFoundError:
        return {"error": "skill_not_found", "name": name, "available": [s["name"] for s in list_skills()]}
