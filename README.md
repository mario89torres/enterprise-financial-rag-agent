# Enterprise Financial RAG Agent

**Investor-relations RAG agent with hybrid retrieval (Chroma + BM25, RRF), an evidence guardrail that abstains instead of guessing, a deterministic calculator tool, and an evaluation suite that runs in CI.**

[![CI](https://github.com/mario89torres/enterprise-financial-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mario89torres/enterprise-financial-rag-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](./LICENSE)

**[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/toiram/meridian-financial-rag-agent)** (extractive mode, no API key needed)

> The sample corpus belongs to a **fictional** entity, *Meridian Financial Group (MFG)*: two quarterly reports (`3T24`, `4T24`) in Spanish. No real company data.

---

## How a question is answered

```mermaid
flowchart LR
    Q["Analyst question"] --> P["Period detection - 3T24 / 4T24 / 3Q24"]
    P --> R["Hybrid retrieval"]
    subgraph R["Hybrid retrieval - app/retrieval/hybrid.py"]
        B["BM25 - rank-bm25"]
        D["Dense - Chroma + sentence-transformers"]
        B --> F["Reciprocal Rank Fusion"]
        D --> F
    end
    F --> G{"Evidence guardrail"}
    G -->|"not supported"| A["Abstain"]
    G -->|"supported"| C["Calculator tool - figures from evidence"]
    C --> S["Synthesis - Gemini, or extractive offline"]
```

1. **Ingestion** (`app/ingest`, `app/retrieval/corpus.py`): Markdown reports are split into one chunk per `##` section and PDFs into one chunk per page, each tagged with its period (`3Q24` and `3T24` both normalise to `3T24`).
2. **Hybrid retrieval** (`app/retrieval/hybrid.py`): BM25 over accent-normalised tokens plus a Chroma vector index built with the sentence-transformers model in `EMBEDDING_MODEL_NAME` (default `BAAI/bge-m3`). Both rankings are merged with Reciprocal Rank Fusion (`k = 60`). A period named in the question becomes a metadata filter for both retrievers. If the embedding model cannot be loaded, the retriever runs BM25 only and reports `retrieval_mode = "bm25"` with the reason, instead of failing silently.
3. **Evidence guardrail** (`app/agent/orchestrator.py`): the agent abstains when the retrieved text does not contain the question's specific terms, or when the question asks for a period that is not in the corpus (e.g. `2T24`). Gemini is never called without evidence.
4. **Calculator tool** (`app/agent/tools/calculator.py`): period-over-period changes are computed deterministically from figures extracted from the retrieved text (`app/agent/extract.py`), only between the periods the user named (or the two reported quarters when none is named). Charts are built from the same extracted figures; nothing is hard-coded.
5. **Synthesis**: with `GEMINI_API_KEY`, Gemini writes the answer from the retrieved context and the verified calculations. Without a key, the agent returns the supporting report sections and the calculation (extractive mode).

---

## Evaluation

`data/evaluation_dataset.json` holds 20 hand-written questions: 15 answerable (single-period extraction, cross-quarter comparison, one calculation) and 5 out-of-scope (cryptocurrency investment, share price, CEO, branch openings, a period not in the corpus).

```bash
python scripts/evaluate.py --json eval_report.json
```

| Metric | Definition |
| :--- | :--- |
| `answer_accuracy` | answerable questions whose answer contains every expected figure |
| `abstention_recall` | out-of-scope questions where the agent abstained |
| `false_abstentions` | answerable questions where the agent wrongly abstained |
| `citation_period_accuracy` | answers whose citations come from the required period(s) |

Latest local run (BM25 mode, extractive answers): answer accuracy **15/15**, abstention recall **5/5**, false abstentions **0**, citation-period accuracy **0.93**. The CI job `eval-real-embeddings` reruns the evaluation in hybrid mode with a real multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) on every push and publishes the report as a build artifact.

**Limits, stated plainly:** the set is small and hand-written for a two-report corpus, and extractive answers are scored on figure presence, not on prose quality. It is a regression check for retrieval, abstention and the calculator, not a benchmark.

---

## Quickstart

```bash
cp .env.example .env            # GEMINI_API_KEY is optional
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app/ui/streamlit_app.py
```

Lexical-only mode (no model download): set `EMBEDDING_MODEL_NAME=` in `.env`.

### Docker

```bash
docker compose up --build       # UI on http://localhost:8501
```

### Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The unit tests exercise the real Chroma + RRF path with a deterministic hashing embedder (`tests/_hash_embedder.py`), so they run offline in seconds.

---

## Project layout

```text
app/
  agent/orchestrator.py     # pipeline, guardrails, Gemini + extractive orchestrators
  agent/extract.py          # figure extraction from retrieved evidence
  agent/tools/calculator.py # deterministic financial calculator
  retrieval/hybrid.py       # BM25 + Chroma dense retrieval, RRF fusion
  retrieval/corpus.py       # Markdown and PDF ingestion
  ingest/                   # parsers
  ui/streamlit_app.py       # Streamlit chat UI
data/raw_docs/              # fictional Meridian 3T24 / 4T24 reports
data/evaluation_dataset.json
scripts/evaluate.py
tests/
```

---

## Author

**Mario Alberto Torres Cruz** — AI Systems Engineer & AI Agent Orchestrator
[LinkedIn](https://www.linkedin.com/in/mario-torres-toiram) · [GitHub](https://github.com/mario89torres) · Author of [*La IA Construye, el Humano Decide*](https://www.amazon.com.mx/dp/B0HDY9NYZ5)
