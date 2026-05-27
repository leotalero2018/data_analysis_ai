---
name: pdf-extraction
description: Use when reading a PDF whose extracted text is noisy, fragmented, or table-heavy.
when_to_use: Document analyst hits a PDF and the first extraction looks garbled or empty.
---

# PDF Extraction

- Check page_count and the first 200 chars of page 0 before assuming text is good.
- If a page is empty but the file size is large, it's likely a scanned image — say so explicitly and stop; OCR is not in scope for v1.
- For tables in PDFs, prefer asking the user to upload the table as CSV when possible; pdf-extracted tables are unreliable.
- Cite by page number ("p. 3") when answering questions, so the user can verify.
