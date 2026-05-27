import pytest
from deep_agent.skills.registry import list_skills, load_skill, SkillNotFoundError


def test_list_skills_returns_all_five():
    names = {s["name"] for s in list_skills()}
    assert names == {"pandas-analysis", "chart-design", "pdf-extraction", "rag-search", "report-structure"}


def test_each_skill_has_description():
    for s in list_skills():
        assert s["description"]
        assert s["when_to_use"]


def test_load_skill_returns_body():
    body = load_skill("pandas-analysis")
    assert "# Pandas Analysis" in body
    assert "---" not in body.split("\n")[0]  # frontmatter stripped


def test_load_unknown_raises():
    with pytest.raises(SkillNotFoundError):
        load_skill("not-a-skill")
