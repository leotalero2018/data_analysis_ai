import pytest
from deep_agent.service.metrics import ErrorClass, _validate_error_class


def test_error_class_enum_values():
    expected = {
        "llm_rate_limit", "llm_timeout", "llm_other",
        "e2b_timeout", "e2b_exec_error",
        "parse_error", "spawn_budget_exhausted", "unknown",
    }
    assert {e.value for e in ErrorClass} == expected


def test_validate_accepts_enum_and_string():
    assert _validate_error_class(None) is None
    assert _validate_error_class(ErrorClass.LLM_TIMEOUT) == "llm_timeout"
    assert _validate_error_class("e2b_timeout") == "e2b_timeout"


def test_validate_rejects_unknown_string():
    with pytest.raises(ValueError):
        _validate_error_class("not_a_class")
