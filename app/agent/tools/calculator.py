import operator
from typing import Literal

def financial_calculator(
    val1: float,
    val2: float,
    operation: Literal["pct_change", "diff", "ratio", "sum"]
) -> dict:
    """
    Herramienta determinista para calcular métricas financieras y evitar alucinaciones aritméticas.
    - pct_change: Variación porcentual ((val1 - val2) / val2) * 100
    - diff: Diferencia simple (val1 - val2)
    - ratio: Razón (val1 / val2)
    - sum: Suma (val1 + val2)
    """
    if operation == "pct_change":
        if val2 == 0:
            return {"error": "División por cero al calcular variación porcentual."}
        change = ((val1 - val2) / abs(val2)) * 100
        return {
            "val_actual": val1,
            "val_anterior": val2,
            "pct_change": round(change, 2),
            "formatted": f"{change:+.2f}%"
        }
    elif operation == "diff":
        diff = val1 - val2
        return {
            "val1": val1,
            "val2": val2,
            "diff": round(diff, 2)
        }
    elif operation == "ratio":
        if val2 == 0:
            return {"error": "División por cero en ratio."}
        ratio = val1 / val2
        return {
            "val1": val1,
            "val2": val2,
            "ratio": round(ratio, 4)
        }
    elif operation == "sum":
        return {
            "sum": round(val1 + val2, 2)
        }
    return {"error": f"Operación no soportada: {operation}"}
