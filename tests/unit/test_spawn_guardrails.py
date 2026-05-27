from deep_agent.tools.spawn import SpawnController, ToolAllowlistError, SpawnBudgetError

GLOBAL_TOOLS = {"read_file": object(), "list_files": object(), "load_skill": object()}


def test_unknown_tool_rejected():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=5)
    out = c.request(role_name="x", system_prompt="p", allowed_tools=["read_file", "not_a_tool"])
    assert isinstance(out, dict) and out.get("error") == "tool_allowlist_violation"


def test_recursive_spawn_rejected_in_payload():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=5)
    out = c.request(role_name="x", system_prompt="p", allowed_tools=["spawn_specialist"])
    assert isinstance(out, dict) and out.get("error") == "tool_allowlist_violation"


def test_budget_enforced():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=2)
    c.record_spawn()
    c.record_spawn()
    out = c.request(role_name="x", system_prompt="p", allowed_tools=["read_file"])
    assert isinstance(out, dict) and out.get("error") == "spawn_budget_exhausted"


def test_happy_path_returns_validated_request():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=5)
    out = c.request(role_name="translator", system_prompt="translate to es", allowed_tools=["read_file"])
    assert out["role_name"] == "translator"
    assert out["allowed_tools"] == ["read_file"]
    assert "spawn_id" in out
