from pathlib import Path
from deep_agent.parsers.tabular import parse_tabular_schema

FIX = Path(__file__).parent.parent / "fixtures"


def test_csv_schema():
    hint = parse_tabular_schema(str(FIX / "sales.csv"))
    assert hint["row_count"] == 4
    assert set(hint["columns"].keys()) == {"month", "region", "revenue"}
    assert hint["columns"]["revenue"] in ("int64", "Int64", "float64")
