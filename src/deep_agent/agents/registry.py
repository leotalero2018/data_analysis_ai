from deep_agent.agents.prompts import (
    DOCUMENT_ANALYST_PROMPT, TABULAR_ANALYST_PROMPT, REPORT_WRITER_PROMPT,
)


_CORE = [
    {
        "name": "document_analyst",
        "description": "Read and reason over PDFs, Word docs, and text files.",
        "prompt": DOCUMENT_ANALYST_PROMPT,
        "tools": ["read_file", "list_files", "search_chunks", "list_skills", "load_skill"],
    },
    {
        "name": "tabular_analyst",
        "description": "Run pandas code on CSV/Excel/JSON in a sandbox.",
        "prompt": TABULAR_ANALYST_PROMPT,
        "tools": ["read_file", "list_files", "run_python", "list_skills", "load_skill"],
    },
    {
        "name": "report_writer",
        "description": "Compose the final markdown answer.",
        "prompt": REPORT_WRITER_PROMPT,
        "tools": ["read_file", "write_file", "list_skills", "load_skill"],
    },
]


def core_subagents() -> list[dict]:
    """Return the registered core sub-agents (deepcopy-safe)."""
    return [dict(a) for a in _CORE]
