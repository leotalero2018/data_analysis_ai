from pathlib import Path
from deep_agent.config import get_settings
from deep_agent.parsers.tabular import parse_tabular_schema, write_schema_sidecar
from deep_agent.parsers.pdf import extract_pdf
from deep_agent.parsers.docx import extract_docx
from deep_agent.storage.files import sidecar_path

TABULAR_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}
PDF_EXTS = {".pdf"}
DOCX_EXTS = {".docx"}
TEXT_EXTS = {".txt", ".md"}


class PdfTooManyPagesError(ValueError):
    """PDF exceeds MAX_PDF_PAGES."""


class TabularTooManyRowsError(ValueError):
    """Tabular file exceeds MAX_TABULAR_ROWS."""


def parse_upload(storage_path: str, *, filename: str, mime: str | None) -> dict:
    """Parse an uploaded file. Enforces post-parse upload caps (spec §4):
    PDFs over MAX_PDF_PAGES or tabular files over MAX_TABULAR_ROWS are rejected
    with a dedicated exception that the caller surfaces inline.
    """
    s = get_settings()
    ext = Path(filename).suffix.lower()
    if ext in TABULAR_EXTS:
        hint = parse_tabular_schema(storage_path)
        if hint.get("row_count", 0) > s.max_tabular_rows:
            raise TabularTooManyRowsError(
                f"{filename} has {hint['row_count']} rows; cap is {s.max_tabular_rows}"
            )
        sidecar = write_schema_sidecar(storage_path, hint)
        return {"kind": "tabular", "schema": hint, "sidecar_path": sidecar}
    if ext in PDF_EXTS:
        data = extract_pdf(storage_path)
        if data["page_count"] > s.max_pdf_pages:
            raise PdfTooManyPagesError(
                f"{filename} has {data['page_count']} pages; cap is {s.max_pdf_pages}"
            )
        txt_path = sidecar_path(storage_path, ".txt")
        Path(txt_path).write_text(data["text"])
        return {"kind": "document", "text": data["text"], "pages": data["pages"], "sidecar_path": txt_path}
    if ext in DOCX_EXTS:
        text = extract_docx(storage_path)
        txt_path = sidecar_path(storage_path, ".txt")
        Path(txt_path).write_text(text)
        return {"kind": "document", "text": text, "pages": [text], "sidecar_path": txt_path}
    if ext in TEXT_EXTS:
        text = Path(storage_path).read_text(errors="replace")
        return {"kind": "document", "text": text, "pages": [text], "sidecar_path": storage_path}
    raise ValueError(f"Unsupported file extension: {ext}")
