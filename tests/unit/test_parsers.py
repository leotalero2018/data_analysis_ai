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


import pytest
from deep_agent.parsers.dispatch import parse_upload, PdfTooManyPagesError, TabularTooManyRowsError


def _reset_settings():
    import deep_agent.config as cfg
    cfg._settings = None


def test_dispatch_csv(tmp_path):
    src = tmp_path / "data.csv"
    src.write_text("a,b\n1,2\n3,4\n")
    result = parse_upload(str(src), filename="data.csv", mime="text/csv")
    assert result["kind"] == "tabular"
    assert result["schema"]["row_count"] == 2


def test_dispatch_unknown():
    with pytest.raises(ValueError):
        parse_upload("/tmp/x.xyz", filename="x.xyz", mime="application/octet-stream")


def test_dispatch_csv_rejects_over_row_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_TABULAR_ROWS", "2")
    _reset_settings()
    src = tmp_path / "big.csv"
    src.write_text("a,b\n1,2\n3,4\n5,6\n")
    with pytest.raises(TabularTooManyRowsError):
        parse_upload(str(src), filename="big.csv", mime="text/csv")


def test_dispatch_pdf_rejects_over_page_cap(tmp_path, monkeypatch):
    from unittest.mock import patch
    monkeypatch.setenv("MAX_PDF_PAGES", "1")
    _reset_settings()
    src = tmp_path / "x.pdf"
    src.write_bytes(b"%PDF-1.4\n%%EOF\n")
    fake = {"page_count": 5, "pages": ["a"] * 5, "text": "a"}
    with patch("deep_agent.parsers.dispatch.extract_pdf", return_value=fake):
        with pytest.raises(PdfTooManyPagesError):
            parse_upload(str(src), filename="x.pdf", mime="application/pdf")
