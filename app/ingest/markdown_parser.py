import re
from pathlib import Path
from typing import List, Dict, Any

class MarkdownFinancialParser:
    """Parsea documentos financieros estructurados en Markdown."""
    
    @staticmethod
    def parse_file(file_path: Path) -> List[Dict[str, Any]]:
        text = file_path.read_text(encoding="utf-8")
        periodo_match = re.search(r"(\d[tT]\d{2})", file_path.name)
        periodo = periodo_match.group(1).upper() if periodo_match else "N/A"
        
        # Dividir por secciones '## '
        raw_sections = text.split("\n## ")
        chunks = []
        
        for idx, sec in enumerate(raw_sections):
            content = sec if idx == 0 else f"## {sec}"
            lines = content.strip().split("\n")
            header = lines[0].replace("#", "").strip() if lines else "General"
            
            # Detectar si contiene tabla Markdown
            has_table = any("|" in line for line in lines)
            
            chunks.append({
                "id": f"{file_path.stem}_sec_{idx}",
                "content": content.strip(),
                "metadata": {
                    "source": file_path.name,
                    "section": header,
                    "periodo": periodo,
                    "has_table": has_table
                }
            })
        return chunks

if __name__ == "__main__":
    docs_dir = Path("data/raw_docs")
    all_chunks = []
    for md_file in docs_dir.glob("*.md"):
        parsed = MarkdownFinancialParser.parse_file(md_file)
        all_chunks.extend(parsed)
        print(f"[{md_file.name}] {len(parsed)} chunks extraídos.")
    
    print(f"\nTotal chunks generados: {len(all_chunks)}")
    for c in all_chunks[:3]:
        print(f"\n--- Chunk: {c['metadata']} ---\n{c['content'][:180]}...")
