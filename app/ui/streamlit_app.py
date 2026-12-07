import streamlit as st
import os
import sys
import pandas as pd
from pathlib import Path

# Asegurar path de importación
sys.path.append(str(Path(__file__).parent.parent.parent))

from app.agent.orchestrator import GeminiAgentOrchestrator
from app.config import settings

# 1. Configuración de página con branding Meridian
st.set_page_config(
    page_title="Meridian IR - Asistente Agéntico Financiero",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Estilos personalizados Meridian (Rojo Institucional #4F46E5, Gris #5C5E60, Fondo limpio)
st.markdown("""
<style>
    :root {
        --meridian-red: #4F46E5;
        --meridian-dark: #2B2B2B;
        --meridian-gray: #F4F6F8;
    }
    .main-header {
        display: flex;
        align-items: center;
        gap: 20px;
        padding: 12px 24px;
        background: linear-gradient(90deg, #FFFFFF 0%, #FFF5F5 100%);
        border-radius: 12px;
        border-left: 6px solid #4F46E5;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 24px;
    }
    .main-header h1 {
        color: #2B2B2B;
        font-size: 26px;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #5C5E60;
        margin: 4px 0 0 0;
        font-size: 14px;
    }
    .badge-tag {
        display: inline-block;
        background: #4F46E5;
        color: white;
        padding: 3px 10px;
        border-radius: 16px;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .stChatMessage {
        border-radius: 10px;
    }
    .tool-badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .tool-badge.active {
        background: #FEF2F2;
        color: #991B1B;
        border-color: #FECACA;
    }
    .quick-chip {
        display: inline-block;
        padding: 4px 12px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        font-size: 12px;
        color: #1E293B;
        cursor: pointer;
        transition: all 0.2s;
    }
</style>
""", unsafe_allow_html=True)

# 3. Encabezado principal con Logotipo SVG oficial de Meridian
meridian_svg_logo = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 65" width="220" height="48">
  <rect width="60" height="60" rx="8" fill="#4F46E5"/>
  <circle cx="30" cy="30" r="14" fill="#FFFFFF"/>
  <rect x="25" y="16" width="10" height="28" fill="#4F46E5"/>
  <text x="75" y="42" font-family="'Helvetica Neue', Arial, sans-serif" font-size="34" font-weight="900" fill="#4F46E5" letter-spacing="1">MERIDIAN</text>
  <text x="77" y="58" font-family="'Helvetica Neue', Arial, sans-serif" font-size="11" font-weight="600" fill="#5C5E60" letter-spacing="2">RELACIÓN CON INVERSIONISTAS</text>
</svg>
"""

st.markdown(f"""
<div class="main-header">
    <div>{meridian_svg_logo}</div>
    <div style="flex-grow: 1;">
        <h1>Asistente Agéntico de Inteligencia Financiera</h1>
        <p>Análisis de reportes trimestrales (1T–4T 2024 / 2025), métricas clave (ROE, MIN, ICOR) y citas de fuentes oficiales.</p>
    </div>
    <div>
        <span class="badge-tag">ENTERPRISE AGENT DEMO</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 4. Barra Lateral (Sidebar)
with st.sidebar:
    st.markdown(meridian_svg_logo, unsafe_allow_html=True)
    st.divider()
    
    st.subheader("⚙️ Configuración y Estado")
    has_gemini = bool(settings.gemini_api_key or os.getenv("GEMINI_API_KEY"))
    if has_gemini:
        st.success(f"🟢 Motor Activo: **Gemini ({settings.gemini_model_name})**")
    else:
        st.info("🔵 **Modo demo (sin LLM):** respuestas extractivas con los fragmentos del reporte y los cálculos verificados. "
                "Con `GEMINI_API_KEY` se activa la redacción con Gemini.")

    st.info("📊 **Corpus:** reportes trimestrales de Meridian Financial Group, entidad ficticia (3T24, 4T24)")
    
    with st.expander("🛠️ Herramientas & Capacidades", expanded=True):
        st.markdown("- 🔍 **Recuperador RAG con Filtro por Periodo**")
        st.markdown("- 🧮 **Calculadora Financiera** (Variaciones % & ratios)")
        st.markdown("- 🛡️ **Guardrails Anti-alucinación**")
        st.markdown("- 📑 **Citas exactas a nivel documento y periodo**")

    with st.expander("💡 Preguntas sugeridas"):
        st.caption("• ¿Cuál fue la Utilidad Neta en 4T24 y cómo cambió respecto a 3T24?")
        st.caption("• ¿A cuánto ascendió la Cartera de Crédito Total en 3T24?")
        st.caption("• ¿Cuáles fueron el ROE y el ICOR reportados en 4T24?")

    if st.button("🧹 Limpiar Conversación", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# 5. Instanciar agente orquestador
@st.cache_resource
def get_agent():
    return GeminiAgentOrchestrator()

agent = get_agent()

# 6. Historial de mensajes y preguntas rápidas
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "¡Bienvenido al canal de **Relación con Inversionistas de Meridian Financial Group**!\n\n"
                "Puedo responder preguntas precisas sobre los reportes financieros oficiales (estados de resultados, "
                "balance general, cartera de crédito, índices de capitalización e indicadores de rentabilidad como ROE o MIN).\n\n"
                "*Todas las cifras cuentan con validación de fuente y citas exactas.*"
            ),
            "citations": [],
            "tools_executed": ["tool_retrieval_engine"]
        }
    ]

# Sugerencias rápidas interactivas (1 clic)
st.markdown("##### 💡 Consultas sugeridas para evaluación rápida:")
col1, col2, col3 = st.columns(3)
quick_prompt = None

with col1:
    if st.button("📊 Utilidad 4T24", width="stretch", help="Consulta puntual de resultados y crecimiento anual"):
        quick_prompt = "¿Cuál fue la Utilidad Neta de Meridian en el 4T24 y cómo cambió respecto a 4T23?"

with col2:
    if st.button("🧮 Comparativa 3T24 vs 4T24", width="stretch", help="Activa la herramienta de cálculo financiero"):
        quick_prompt = "Compara la Utilidad Neta y el ROE entre el 3T24 y el 4T24 calculando la variación porcentual"

with col3:
    if st.button("🛡️ Prueba Guardrail (Cripto)", width="stretch", help="Prueba de no alucinación ante datos fuera de reporte"):
        quick_prompt = "¿Cuánto invirtió Meridian en compra de criptomonedas durante 2024?"

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🔴" if msg["role"] == "assistant" else "👤"):
        if msg.get("tools_executed") and msg["role"] == "assistant":
            badges_html = " ".join([f"<span class='tool-badge active'>⚙️ {t}</span>" for t in msg["tools_executed"]])
            st.markdown(badges_html, unsafe_allow_html=True)
            
        st.markdown(msg["content"])

        # Renderizado de gráfica persistente en historial
        if msg.get("chart_data"):
            cd = msg["chart_data"]
            st.markdown(f"##### 📈 {cd['title']}")
            chart_df = pd.DataFrame(
                {cd["metric_label"]: cd["values"]},
                index=cd["categories"]
            )
            st.bar_chart(chart_df, color="#4F46E5", width="stretch")
        
        # Reporte de trazabilidad persistente de herramientas
        if msg.get("execution_trace"):
            with st.expander("🛠️ Reporte de Ejecución de Tools (Trazabilidad)", expanded=False):
                for step in msg["execution_trace"]:
                    st.markdown(f"**`{step['tool']}` - {step['title']}**")
                    st.caption(step["details"])
                    st.divider()

        if msg.get("citations"):
            with st.expander("📑 Fuentes y Citas Oficiales", expanded=False):
                for cite in msg["citations"]:
                    st.markdown(f"- {cite}")

# 7. Input de usuario o selección rápida
chat_input_val = st.chat_input("Escribe tu consulta financiera (ej. ¿Cuál fue el ROE y la Utilidad Neta en 4T24?)...")
active_prompt = chat_input_val or quick_prompt

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(active_prompt)

    with st.chat_message("assistant", avatar="🔴"):
        # Contenedor visual reactivo de ejecución de tools
        status_box = st.status("🤖 **Orquestando Agente Meridian...**", expanded=True)
        
        with status_box:
            st.write("🔍 **Paso 1: HybridRetriever** (BM25 + Chroma, fusión RRF) filtrando periodos (3T24 / 4T24)...")
            is_calc = any(w in active_prompt.lower() for w in ["variacion", "variación", "crecio", "creció", "cambio", "compara", "calcula", "diferencia"])
            if is_calc:
                st.write("🧮 **Paso 2: FinancialCalculator** activada para pre-cómputo y cálculo determinista...")
                
            st.write("🛡️ **Paso 3: Guardrail de evidencia** (se abstiene si los reportes no respaldan la pregunta)...")
            response_data = agent.answer_question(active_prompt)
            
            tools_used = response_data.get("tools_executed", ["tool_retrieval_engine"])
            status_box.update(label=f"✅ **Completado:** Herramientas ejecutadas [{', '.join(tools_used)}]", state="complete", expanded=False)

        answer_text = response_data.get("answer", "No se pudo procesar la respuesta.")
        citations = response_data.get("citations", [])
        tools_executed = response_data.get("tools_executed", [])
        execution_trace = response_data.get("execution_trace", [])

        # Mostrar badges de herramientas en la respuesta
        if tools_executed:
            badges_html = " ".join([f"<span class='tool-badge active'>⚙️ {t}</span>" for t in tools_executed])
            st.markdown(badges_html, unsafe_allow_html=True)

        st.markdown(answer_text)

        # Renderizado de gráfica condicional reactiva
        chart_data = response_data.get("chart_data")
        if chart_data:
            st.markdown(f"##### 📈 {chart_data['title']}")
            chart_df = pd.DataFrame(
                {chart_data["metric_label"]: chart_data["values"]},
                index=chart_data["categories"]
            )
            st.bar_chart(chart_df, color="#4F46E5", width="stretch")
        
        # Desplegable con el reporte estructurado de las herramientas ejecutadas
        if execution_trace:
            with st.expander("🛠️ Reporte de Ejecución de Tools (Trazabilidad)", expanded=False):
                for step in execution_trace:
                    st.markdown(f"**`{step['tool']}` - {step['title']}**")
                    st.caption(step["details"])
                    st.divider()

        if citations:
            with st.expander("📑 Fuentes y Citas Oficiales", expanded=True):
                for cite in citations:
                    st.markdown(f"- {cite}")
        elif any(p in active_prompt.lower() for p in ["cripto", "bitcoin", "ethereum"]):
            st.info("ℹ️ **Guardrail Activo:** Consulta determinada fuera de reportes oficiales. Citas omitidas para evitar ruido.")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text,
            "citations": citations,
            "tools_executed": tools_executed,
            "execution_trace": execution_trace,
            "chart_data": chart_data
        })
