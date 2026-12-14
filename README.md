# WealthMind 
## Local Advisory Decision Support & Suitability RAG

**WealthMind** is an offline-first, privacy-preserving AI advisory assistant built for wealth management teams. Running entirely on consumer edge hardware via **Ollama**, it enables relationship managers to verify client eligibility, suitability, liquidity rules, and compliance escalation triggers against institutional policy manuals without sending sensitive client data to external cloud APIs.

---

## Problem Statement

Wealth management advisors must cross-check every client recommendation against dozens of interconnected internal documents: product factsheets, investor eligibility guides, risk-profiling policies, liquidity/emergency reserve rules, KYC verification standards, and exception/escalation procedures.

1. **Compliance & Suitability Risk:** Manual cross-checking across 25+ policy and product documents (Fictional) is slow and error-prone missing a single horizon mismatch, incomplete KYC status, or unanswered risk-questionnaire item can result in a compliance breach.
2. **Data Privacy & PII Constraints:** Client financial profiles cannot be uploaded to third-party cloud LLM APIs or permanently indexed into shared vector databases where client records could bleed across sessions.

---

## High level note

* **Hybrid Retrieval with Reciprocal Rank Fusion (RRF):** Combines dense semantic search (**ChromaDB**) with exact keyword/code matching (**Okapi BM25**) over 28 structured institutional documents, ensuring exact policy IDs and numeric thresholds are retrieved alongside conceptual matches.
* **Multi-Turn Context Continuity:** Uses history-aware query rewriting (`contextualize_query`) and `previous_doc_ids` carry-forward so follow-up questions retain active product and policy context across turns.
* **4 GB VRAM Optimization:** Powered by 4-bit quantized **`qwen3:4b-instruct-2507-q4_K_M`** (~2.5 GB weights) with tuned context budget and real-time Server-Sent Events (SSE) token streaming.
* **In-Memory Client Dossier Cross-Checking:** Advisors attach a client PDF directly in the chat bar. Text is extracted in-memory via `pypdf` and cross-checked against retrieved firm policies never written to the shared vector store.

---

## Iterative Architecture & Version Comparison

WealthMind evolved through four benchmarked pipeline iterations evaluated via an automated LLM-as-a-Judge harness (`evaluation/run_generation.py` & `evaluation/run_judge.py`):

| Version | Core Retrieval & Architecture | LLM & Runtime Config | Key Improvements | Limitations / Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **v1 (`v1_pipeline.py`)** | Dense-only vector search (ChromaDB), single-turn query embedding, baseline system prompt | qwen3:1.7b-q4_K_M | End-to-end local RAG over 28 PDFs with document & page citations | Missed exact policy codes (`WM-POL-*`) & numeric thresholds; lost context on turn 2+ |
| **v2 (`v2_pipeline.py`)** | **Hybrid Retrieval** (ChromaDB Dense + BM25 Sparse via RRF) + structured domain/refusal prompt | qwen3:1.7b-q4_K_M | Fixed exact policy-ID and numeric threshold retrieval; sharper out-of-scope refusals | Multi-turn follow-ups still drifted across documents; verbose multi-policy synthesis |
| **v3 (`v3_pipeline.py`)** *(Production)* | Hybrid RRF + **Multi-Turn Query Contextualizer** + **`previous_doc_ids` carry-forward** + **Client PDF Grounding** | **`qwen3:4b-instruct-2507-q4_K_M`**, `NUM_CTX=4608`, tuned `top_k` (`k=10`/`15`) & Flash KV cache | Strong multi-document policy synthesis, low latency on 4 GB VRAM, multi-turn continuity, live SSE streaming | **Selected for production**; optimal balance of faithfulness, latency, and 4 GB VRAM stability |
| **v4 (`v4_pipeline.py`)** | Experimental context-assembly & prompt orchestration variant | `qwen3:4b-instruct-2507-q4_K_M` | Tested alternative prompt/retrieval structuring against `v3` benchmarks | Kept as experimental benchmark baseline; `v3` retained for lower latency & cleaner grounding |

> **Note:** Detailed benchmark prediction and judge reports (`v1`–`v4`) are reproducible locally via `evaluation/run_generation.py` and `evaluation/run_judge.py` using `evaluation/test_cases.json` and `evaluation/test_cases_2.json`.

---

## Disclaimer
The datasets in this repository have been artificially generated for demonstration purposes. They do not contain confidential, proprietary or personal information belonging to any organisation or individual.

  
  ## Repository Structure
  
  ```text
  WealthMind/
  ├── app/
  │   ├── core/config.py             # Paths, Ollama model config, NUM_CTX & retrieval settings
  │   ├── rag/
  │   │   ├── ingest_pdfs.py         # Page-level PDF text extraction & cleaning
  │   │   ├── chunking.py            # Metadata-preserving document chunking
  │   │   ├── building_index.py      # ChromaDB vector index builder
  │   │   ├── v1_pipeline.py         # v1: Baseline dense RAG
  │   │   ├── v2_pipeline.py         # v2: Hybrid Dense + BM25 (RRF) RAG
  │   │   ├── v3_pipeline.py         # v3: Production hybrid RAG + multi-turn + client grounding
  │   │   └── v4_pipeline.py         # v4: Experimental RAG variant
  │   ├── ui/streamlit_app.py        # Multi-chat session-isolated advisor UI + PDF attachment
  │   ├── document_registry.py       # Document ID & metadata lookup utilities
  │   ├── llm.py                     # Ollama client wrapper
  │   └── main.py                    # FastAPI server (/health, /api/v1/chat/stream, /api/v1/client-context/extract)
  ├── datasets/
  │   ├── aureus_master_business_data.json
  │   ├── document_registry.json
│   ├── product_alpha_master_spec.json
│   └── product_beta_master_spec.json
├── evaluation/
│   ├── run_generation.py          # Batch prediction runner across pipeline versions
│   ├── run_judge.py               # Automated LLM-as-a-Judge evaluation scorer
│   ├── test_cases.json            # Core policy & product benchmark suite
│   └── test_cases_2.json          # Extended multi-turn & edge-case benchmark suite
├── knowledge_base/                # 28 institutional PDFs (advisor manuals, ops, policies, products)
├── Modelfile                      # Custom Ollama model configuration
└── requirements.txt               # Python dependencies


