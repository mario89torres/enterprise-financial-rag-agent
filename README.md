# Enterprise Financial RAG Agent

**Agentic Investor-Relations RAG System with Hybrid Ingestion, Financial Calculator Tool-Calling & Hallucination Abstention Evaluation**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)](#quickstart)
[![FastAPI + Streamlit](https://img.shields.io/badge/Stack-LangChain%20%C2%B7%20ChromaDB%20%C2%B7%20Streamlit-4F46E5?style=flat-square)](#architecture)
[![Docker Ready](https://img.shields.io/badge/Container-Docker%20Compose-0EA5E9?style=flat-square)](#docker-deployment)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](./LICENSE)

> Sample corpus anonymized under fictional benchmark entity **Meridian Financial Group (MFG)** (`3Q24` / `4Q24` financial reports).

---

## Architecture

```mermaid
flowchart LR
    Docs["Quarterly Reports - Markdown and PDF"] --> Ingest["Ingestion Parsers - app/ingest"]
    Ingest --> Vec["Vector Store - Chroma DB + BGE-M3 Embeddings"]
    User["Analyst Query - Streamlit UI"] --> Orch["Agentic Orchestrator - app/agent/orchestrator.py"]
    Orch -->|"Retrieve grounded passages"| Vec
    Orch -->|"Deterministic math verification"| Calc["Financial Calculator Tool - calculator.py"]
    Orch -->|"Synthesize or abstain if ungrounded"| LLM["LLM Provider - Gemini / Anthropic / Deterministic Fallback"]
```

### Key Capabilities
- **Multi-Format Financial Document Ingestion:** Parses structured Markdown and PDF quarterly filings (`app/ingest/markdown_parser.py`, `pdf_parser.py`, `parser.py`) into period-tagged chunks (`3T24` / `4T24`).
- **Deterministic Tool-Calling Verification:** Delegates YoY growth, percentage deltas, and ratio calculations to `app/agent/tools/calculator.py` instead of relying on LLM mental arithmetic.
- **Explicit Abstention & Evaluation Suite:** Includes `data/evaluation_dataset.json` covering single-period extraction, cross-quarter comparative reasoning (`ROE`/`ICOR`), YoY growth checks, and an adversarial out-of-scope query (`eval_04`) verifying zero hallucination.
- **Graceful Deterministic Fallback:** Operates transparently with deterministic grounded synthesis even when no external LLM API key is configured.

---

## Quickstart

```bash
# 1. Configure environment
cp .env.example .env
# Add GEMINI_API_KEY or ANTHROPIC_API_KEY (optional: deterministic fallback works offline)

# 2. Install dependencies and launch UI
pip install -r requirements.txt
streamlit run app/ui/streamlit_app.py
```

### Docker Deployment

```bash
docker compose up --build
```

### Running Unit Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Author

**Mario Alberto Torres Cruz** — AI Systems Engineer & Agentic Workflow Architect
[LinkedIn](https://linkedin.com/in/mario-torres-toiram) · [GitHub](https://github.com/mario89torres) · Author of [*La IA Construye, el Humano Decide*](https://www.amazon.com.mx/dp/B0HDY9NYZ5)
