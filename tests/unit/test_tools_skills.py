from deep_agent.tools.skills_tools import list_skills_tool, load_skill_tool


def test_list_skills_tool_returns_summaries():
    out = list_skills_tool()
    names = {s["name"] for s in out}
    assert "pandas-analysis" in names


def test_load_skill_tool_returns_body():
    body = load_skill_tool("pandas-analysis")
    assert "Pandas Analysis" in body


def test_load_unknown_returns_error_envelope():
    out = load_skill_tool("not-a-skill")
    assert isinstance(out, dict) and out.get("error")
