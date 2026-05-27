from deep_agent.agents.registry import core_subagents


def test_core_registry_has_three():
    agents = core_subagents()
    names = {a["name"] for a in agents}
    assert names == {"document_analyst", "tabular_analyst", "report_writer"}


def test_each_agent_has_tools_and_prompt():
    for a in core_subagents():
        assert a["prompt"]
        assert isinstance(a["tools"], list)
        assert "list_skills" in a["tools"] and "load_skill" in a["tools"]
