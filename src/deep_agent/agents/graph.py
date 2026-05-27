from __future__ import annotations
import uuid
from typing import Any
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from deepagents import create_deep_agent

from deep_agent.agents.registry import core_subagents
from deep_agent.agents.prompts import PLANNER_PROMPT
from deep_agent.tools.files import VirtualFS
from deep_agent.tools.run_python import LazySandboxHandle, build_run_python
from deep_agent.tools.search import search_chunks
from deep_agent.tools.skills_tools import list_skills_tool, load_skill_tool
from deep_agent.tools.spawn import SpawnController


def _wrap_tools(vfs: VirtualFS, conversation_id: uuid.UUID, run_python_fn) -> dict[str, StructuredTool]:
    tools: dict[str, StructuredTool] = {}

    tools["read_file"] = StructuredTool.from_function(
        name="read_file",
        description="Read a file at /files/<name> (uploads) or /scratch/<name> (writable).",
        func=lambda path: vfs.read_file(path),
    )
    tools["list_files"] = StructuredTool.from_function(
        name="list_files",
        description="List files at /files/ (uploads) or /scratch/.",
        func=lambda path="/files/": vfs.list_files(path),
    )
    tools["write_file"] = StructuredTool.from_function(
        name="write_file",
        description="Write a text file under /scratch/<name>.",
        func=lambda path, content: vfs.write_file(path, content),
    )
    tools["search_chunks"] = StructuredTool.from_function(
        name="search_chunks",
        description="Semantic search across uploaded document chunks for this conversation. Returns top-k results.",
        func=lambda query, k=5: search_chunks(conversation_id=conversation_id, query=query, k=k),
    )
    tools["run_python"] = StructuredTool.from_function(
        name="run_python",
        description="Run Python code in a sandbox. Files are at /data/. Save outputs to /out/. Returns {exit_code,stdout,stderr}.",
        func=run_python_fn,
    )
    tools["list_skills"] = StructuredTool.from_function(
        name="list_skills",
        description="List available skills (name, description, when_to_use).",
        func=lambda: list_skills_tool(),
    )
    tools["load_skill"] = StructuredTool.from_function(
        name="load_skill",
        description="Load a skill's markdown body by name.",
        func=lambda name: load_skill_tool(name),
    )
    return tools


def build_agent(
    *,
    llm,
    vfs: VirtualFS,
    sandbox_handle: LazySandboxHandle,
    conversation_id: uuid.UUID,
    max_spawns: int,
) -> tuple[Any, SpawnController]:
    run_python_fn = build_run_python(sandbox_handle)
    base_tools = _wrap_tools(vfs, conversation_id, run_python_fn)

    spawn_ctrl = SpawnController(global_tools=base_tools, max_spawns=max_spawns)

    def spawn_specialist(role_name: str, system_prompt: str, allowed_tools: list[str]) -> dict:
        descriptor = spawn_ctrl.request(
            role_name=role_name, system_prompt=system_prompt, allowed_tools=allowed_tools,
        )
        if "error" in descriptor:
            return descriptor
        spawn_ctrl.record_spawn()

        tools_for_spawn = [base_tools[name] for name in descriptor["allowed_tools"]]
        spawn_agent = create_react_agent(
            llm,
            tools=tools_for_spawn,
            prompt=descriptor["system_prompt"],
        )
        result_state = spawn_agent.invoke(
            {"messages": [HumanMessage(content="Proceed with the task described in your instructions.")]},
        )
        final_message = result_state["messages"][-1]
        answer = getattr(final_message, "content", "") or ""
        spawn_ctrl.history[-1]["answer"] = answer

        return {
            "spawn_id": descriptor["spawn_id"],
            "role_name": descriptor["role_name"],
            "allowed_tools": descriptor["allowed_tools"],
            "answer": answer,
        }

    base_tools["spawn_specialist"] = StructuredTool.from_function(
        name="spawn_specialist",
        description=(
            "Create and run a one-shot ad-hoc specialist sub-agent. "
            "Args: role_name (string), system_prompt (string — must contain the full task description), "
            "allowed_tools (list of tool names drawn from the global registry; cannot include 'spawn_specialist'). "
            "Returns {spawn_id, role_name, allowed_tools, answer} on success, or {error, ...} on guardrail violation. "
            "The spawned agent runs inline and is discarded; do not call it twice for the same task."
        ),
        func=spawn_specialist,
    )

    subagents = []
    for a in core_subagents():
        subagents.append({
            "name": a["name"],
            "description": a["description"],
            "prompt": a["prompt"],
            "tools": [base_tools[t] for t in a["tools"]],
        })

    planner_tools = [base_tools[name] for name in (
        "read_file", "list_files", "write_file",
        "list_skills", "load_skill", "spawn_specialist",
    )]

    agent = create_deep_agent(
        tools=planner_tools,
        instructions=PLANNER_PROMPT.format(max_spawns=max_spawns),
        subagents=subagents,
        model=llm,
    )
    return agent, spawn_ctrl
