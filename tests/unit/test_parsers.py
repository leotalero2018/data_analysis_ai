from pathlib import Path
from deep_agent.parsers.tabular import parse_tabular_schema
from deep_agent.parsers.pdf import extract_pdf
from deep_agent.parsers.docx import extract_docx

FIX = Path(__file__).parent.parent / "fixtures"


def test_csv_schema():
    hint = parse_tabular_schema(str(FIX / "sales.csv"))
    assert hint["row_count"] == 4
    assert set(hint["columns"].keys()) == {"month", "region", "revenue"}
    assert hint["columns"]["revenue"] in ("int64", "Int64", "float64")


def test_pdf_extracts_text_and_pages():
    result = extract_pdf(str(FIX / "sample.pdf"))
    assert result["page_count"] >= 1
    assert isinstance(result["text"], str)
    assert isinstance(result["pages"], list)


def test_docx_extracts_text():
    text = extract_docx(str(FIX / "sample.docx"))
    assert "Hello deep agent" in text
