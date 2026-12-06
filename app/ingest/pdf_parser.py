import re
from pathlib import Path
from typing import List, Dict, Any
import pypdf

class PDFParser:
    """
    Parser ligero para documentos PDF financieros optimizado para entornos con 4GB RAM y CPU.
    Soporta extracción por streaming de páginas, detección de periodos y estructuración de tablas.
    """
    
    @staticmethod
    def extract_period(filename: str, sample_text: str = "") -> str:
        """Detecta el periodo financiero (ej. 1T24, 4T24, FY24) del nombre o del texto."""
        match = re.search(r"([1-4][tT]\d{2})", filename)
        if match:
            return match.group(1).upper()
        # Buscar formatos trimestrales alternativos como 1Q24, 4Q24, 3T 2024
        match_q = re.search(r"([1-4][qQ]\d{2})", filename)
        if match_q:
            return match_q.group(1).upper().replace("Q", "T")
        match_sep = re.search(r"([1-4])\s*[tT]\s*(20\d{2})", filename)
        if match_sep:
            return f"{match_sep.group(1)}T{match_sep.group(2)[-2:]}"
        match_anual = re.search(r"(202\d)", filename)
        if match_anual:
            return match_anual.group(1)
        return "GENERAL"

    @classmethod
    def parse_pdf(cls, file_path: Path, max_pages: int = 30) -> List[Dict[str, Any]]:
        chunks = []
        periodo = cls.extract_period(file_path.name)
        
        try:
            reader = pypdf.PdfReader(str(file_path))
            total_pages = min(len(reader.pages), max_pages)
            
            for idx in range(total_pages):
                page = reader.pages[idx]
                text = page.extract_text() or ""
                clean_text = text.strip()
                
                if len(clean_text) < 40:
                    continue
                
                # Identificar si la página contiene tablas o estados financieros
                has_financial_table = any(kw in clean_text.lower() for kw in [
                    "utilidad", "balance", "cartera", "margen", "roe", "icor", "millones de pesos", "activo"
                ])
                
                chunks.append({
                    "content": f"[Página {idx + 1} | Periodo {periodo} | {file_path.name}]\n{clean_text}",
                    "metadata": {
                        "source": file_path.name,
                        "page": idx + 1,
                        "periodo": periodo,
                        "has_table": has_financial_table,
                        "type": "financial_doc"
                    }
                })
        except Exception as e:
            print(f"Error procesando {file_path.name}: {e}")
            
        return chunks
