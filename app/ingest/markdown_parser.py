from pathlib import Path
from typing import Any, Dict, List

from app.ingest.pdf_parser import PDFParser


class MarkdownFinancialParser:
    """Splits a Markdown financial report into one chunk per '## ' section.

    The reporting period (e.g. 3T24) is taken from the file name; both the Spanish
    "3T24" and English "3Q24" spellings are normalised to "3T24".
    """

    MIN_CHARS = 80  # drop title-only fragments

    @staticmethod
    def parse_file(file_path: Path) -> List[Dict[str, Any]]:
        text = file_path.read_text(encoding="utf-8")
        periodo = PDFParser.extract_period(file_path.name)

        chunks: List[Dict[str, Any]] = []
        for idx, sec in enumerate(text.split("\n## ")):
            content = (sec if idx == 0 else f"## {sec}").strip()
            if len(content) < MarkdownFinancialParser.MIN_CHARS:
                continue
            lines = content.split("\n")
            header = lines[0].replace("#", "").strip() or "General"
            chunks.append({
                "id": f"{file_path.stem}_sec_{idx}",
                "content": content,
                "metadata": {
                    "source": file_path.name,
                    "section": header,
                    "periodo": periodo,
                    "has_table": any("|" in line for line in lines),
                },
            })
        return chunks


if __name__ == "__main__":
    for md_file in sorted(Path("data/raw_docs").glob("*.md")):
        parsed = MarkdownFinancialParser.parse_file(md_file)
        print(f"[{md_file.name}] {len(parsed)} chunks")
        for c in parsed:
            print(f"   - {c['metadata']['periodo']} | {c['metadata']['section']}")
