import pdfplumber
from pathlib import Path
from typing import List, Dict, Any

class FinancialDocParser:
    """Extrae texto y tablas preservando la estructura de páginas y formatos financieros."""
    
    @staticmethod
    def parse_pdf(file_path: Path, periodo: str) -> List[Dict[str, Any]]:
        chunks = []
        with pdfplumber.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                # 1. Extraer tablas de la página
                tables = page.extract_tables()
                for table_idx, table in enumerate(tables):
                    if not table or len(table) < 2:
                        continue
                    
                    # Convertir tabla a formato Markdown
                    headers = [str(c or "").strip() for c in table[0]]
                    md_rows = [f"| {' | '.join(headers)} |"]
                    md_rows.append(f"| {' | '.join(['---'] * len(headers))} |")
                    
                    for row in table[1:]:
                        clean_row = [str(c or "").replace("\n", " ").strip() for c in row]
                        md_rows.append(f"| {' | '.join(clean_row)} |")
                    
                    table_md = "\n".join(md_rows)
                    chunks.append({
                        "content": f"### TABLA FINANCIERA (Pág {page_idx}, Periodo {periodo})\n{table_md}",
                        "metadata": {
                            "source": file_path.name,
                            "page": page_idx,
                            "periodo": periodo,
                            "type": "table"
                        }
                    })
                
                # 2. Extraer texto plano
                text = page.extract_text()
                if text and len(text.strip()) > 50:
                    chunks.append({
                        "content": f"[Página {page_idx} | Periodo {periodo}]\n{text.strip()}",
                        "metadata": {
                            "source": file_path.name,
                            "page": page_idx,
                            "periodo": periodo,
                            "type": "text"
                        }
                    })
        return chunks
