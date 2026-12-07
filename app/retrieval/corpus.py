"""Loads the report corpus: Markdown (one chunk per section) and PDF (one chunk per page)."""
from pathlib import Path
from typing import Any, Dict, List, Union

from app.ingest.markdown_parser import MarkdownFinancialParser
from app.ingest.pdf_parser import PDFParser


def load_corpus(raw_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    raw_dir = Path(raw_dir)
    chunks: List[Dict[str, Any]] = []
    for md in sorted(raw_dir.glob("*.md")):
        chunks.extend(MarkdownFinancialParser.parse_file(md))
    for pdf in sorted(raw_dir.glob("*.pdf")):
        for i, c in enumerate(PDFParser.parse_pdf(pdf)):
            c.setdefault("id", f"{pdf.stem}_p{c['metadata'].get('page', i)}")
            chunks.append(c)
    # ids must be unique for the vector store
    seen = set()
    for c in chunks:
        base, n = c["id"], 1
        while c["id"] in seen:
            n += 1
            c["id"] = f"{base}_{n}"
        seen.add(c["id"])
    return chunks
