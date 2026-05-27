import uuid


class ToolAllowlistError(Exception):
    pass


class SpawnBudgetError(Exception):
    pass


class SpawnController:
    """Validates dynamic-spawn requests and tracks per-turn budget.

    Pure logic: no LLM calls, no execution. Returns a validated request descriptor
    (role_name, system_prompt, allowed_tools, spawn_id) that the spawn_specialist
    tool wrapper in agents.graph (Task 26) consumes to build and run a one-shot
    react agent inline.
    """

    FORBIDDEN_TOOLS = {"spawn_specialist"}

    def __init__(self, *, global_tools: dict, max_spawns: int):
        self.global_tools = global_tools
        self.max_spawns = max_spawns
        self.count = 0
        self.history: list[dict] = []

    def request(self, *, role_name: str, system_prompt: str, allowed_tools: list[str]) -> dict:
        if self.count >= self.max_spawns:
            return {"error": "spawn_budget_exhausted", "max": self.max_spawns}
        bad = [t for t in allowed_tools if t in self.FORBIDDEN_TOOLS or t not in self.global_tools]
        if bad:
            return {
                "error": "tool_allowlist_violation",
                "unknown_or_forbidden": bad,
                "available": sorted(self.global_tools.keys() - self.FORBIDDEN_TOOLS),
            }
        spawn_id = str(uuid.uuid4())
        desc = {
            "spawn_id": spawn_id,
            "role_name": role_name,
            "system_prompt": system_prompt,
            "allowed_tools": list(allowed_tools),
        }
        self.history.append(desc)
        return desc

    def record_spawn(self) -> None:
        self.count += 1
