from __future__ import annotations
import uuid
from enum import Enum
from deep_agent.db.session import db_session
from deep_agent.db.models import TurnMetric


class ErrorClass(str, Enum):
    """Pinned taxonomy for turn_metrics.error_class (spec §6)."""
    LLM_RATE_LIMIT = "llm_rate_limit"
    LLM_TIMEOUT = "llm_timeout"
    LLM_OTHER = "llm_other"
    E2B_TIMEOUT = "e2b_timeout"
    E2B_EXEC_ERROR = "e2b_exec_error"
    PARSE_ERROR = "parse_error"
    SPAWN_BUDGET_EXHAUSTED = "spawn_budget_exhausted"
    UNKNOWN = "unknown"


def _validate_error_class(value: ErrorClass | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, ErrorClass):
        return value.value
    return ErrorClass(value).value


def record_turn(
    *, conversation_id: uuid.UUID, model_choice: str, duration_ms: int,
    spawn_count: int, sub_agent_dispatches: int,
    tokens_in: int | None = None, tokens_out: int | None = None,
    e2b_seconds: float | None = None,
    error_class: ErrorClass | str | None = None,
    turn_id: uuid.UUID | None = None,
) -> uuid.UUID:
    if turn_id is None:
        turn_id = uuid.uuid4()
    ec_text = _validate_error_class(error_class)
    with db_session() as db:
        db.add(TurnMetric(
            turn_id=turn_id, conversation_id=conversation_id,
            model_choice=model_choice, duration_ms=duration_ms,
            spawn_count=spawn_count, sub_agent_dispatches=sub_agent_dispatches,
            tokens_in=tokens_in, tokens_out=tokens_out,
            e2b_seconds=e2b_seconds, error_class=ec_text,
        ))
    return turn_id
