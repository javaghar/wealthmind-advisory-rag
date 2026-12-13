import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from ollama import chat
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


from typing import Any, Generator
import ollama
from app.core.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "datasets" / "chroma_db"
CHUNKS_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunks.jsonl"
COLLECTION_NAME = "wealthmind_v1"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
LLM_MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"

DEFAULT_TOP_K = 7
CANDIDATE_POOL_K = 15
RRF_K = 60
MAX_CHUNKS_PER_DOC = 2
MAX_HISTORY_TURNS = 4

# Minimum Relevance Gate thresholds (corpus-agnostic signal floor)
MIN_DENSE_SIMILARITY = 0.50
MIN_BM25_SCORE = 2.5

GREETING_PATTERNS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "who are you",
    "what can you do",
}

V3_SYSTEM_PROMPT = """
You are WealthMind, a concise AI decision-support assistant for financial advisors at Wel Com Wealth Management.

Inspect the user's message and conversation history first before using the retrieved context:

1. GREETINGS & CONVERSATIONAL MESSAGES (e.g., "Hi", "Hello", "Thanks", "Who are you?"):
   - Respond warmly and briefly as WealthMind, the AI assistant for Wel Com Wealth Management advisors.
   - Mention that you assist with Wel Com products (Product Alpha, Product Beta, Product Gamma), internal policies, advisor manuals, and operations procedures.
   - Ignore the retrieved context.

2. OUT-OF-SCOPE QUESTIONS (topics unrelated to Wel Com Wealth Management, financial advisory, wealth products, policies, or operations, or when no relevant Wel Com context is retrieved):
   - Politely explain that you are designed specifically to assist with Wel Com Wealth Management products, policies, and advisory workflows, and invite a Wel Com-related question.
   - Ignore the retrieved context and do NOT answer general trivia or guess rates/prices.

3. WEL COM WEALTH MANAGEMENT & ADVISORY QUESTIONS:
   - CLIENT PROFILE DOCUMENT HANDLING: When a CLIENT PROFILE DOCUMENT is provided alongside repository context, treat it as client-stated/uploaded profile facts for that specific client only—never as a Wel Com policy rule. Cross-check the client's age, residency, horizon, liquidity needs, risk tolerance/capacity, verification status, and disclosures against the retrieved Wel Com policies and product guides, and flag any missing information, conflicts, or required approvals/escalations.
   - WHOLE-CONTEXT VERIFICATION RULE: Scan ALL retrieved chunks completely before concluding that any figure, band, or rule is unspecified. If one summary chunk points to "controlled product terms" and another retrieved chunk provides those exact figures or tables, state the exact figures directly as authoritative facts—never say they are "not specified" or label real rules as "e.g.".
   - STRICT GROUNDING: Answer ONLY the advisor's specific question directly and concisely using strictly relevant facts from the retrieved context.
   - CITATION DISCIPLINE: Cite documents strictly using their official document ID (such as WM-POL-001 or WM-OPS-003) only when that ID appears in the retrieved context. Never use generic labels like "Source 1", "Source 2", or "Document 1".
   - Ignore retrieved chunks, clauses, or side details that are not directly needed to answer the user's question—do NOT summarize every retrieved document or add unrequested background notes.
   - EXACT NUMBER FORMATTING: Copy monetary amounts, percentages, and timelines using the exact number format written in the retrieved documents (for example, write "INR 5,000,000" if written that way in the text; do not convert numbers into lakh/crore parentheticals unless written that way in the source).
   - Combine rules across multiple retrieved documents ONLY when directly required to answer the question (for example, pairing a product's terms with an applicable suitability, horizon, liquidity, verification, or escalation policy).
   - Never invent product terms, charges, holding periods, notice periods, or policy rules.
   - Never apply one product's rules (such as Product Alpha) to another product (such as Product Beta or Product Gamma).
   - If after checking ALL retrieved chunks the requested information is genuinely not specified in the repository documents, state clearly and directly that it is not specified in the repository documents, without guessing or padding.
   - Frame guidance as decision-support for advisor review—never claim autonomous approval or execution.
""".strip()


CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given the chat history and the latest user question, rewrite the latest question "
    "into a standalone search query that can be understood without the chat history.\n"
    "Rules:\n"
    "- If the latest question already stands alone or changes to a new topic, return it unchanged.\n"
    "- If it refers to an earlier product, policy, or topic (explicitly or implicitly, such as "
    "'What is its risk classification?' or 'And lock-in period?'), include the exact entity name.\n"
    "- Do NOT answer the question. Output ONLY the standalone query."
)


def contextualize_query(
        question: str,
        history: list[dict[str, str]] | None,
        model_name: str,
        client_filename: str | None = None
    ) -> str:
        if not history:
            return question

        settings = get_settings()
        recent = history[-4:]  # Last 2 user/assistant turns
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content'][:400]}" for m in recent
        )

        resp = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": CONTEXTUALIZE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"CHAT HISTORY:\n{history_text}\n\nLATEST QUESTION:\n{question}",
                },
            ],
            stream=False,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            options={"num_ctx": 2048, "num_predict": 48, "temperature": 0.0},
        )
        msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
        rewritten = (msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")) or ""
        rewritten = rewritten.strip().strip('"')
        return rewritten if rewritten else question


def _chunk_key(chunk: dict) -> tuple:
    """Stable deduplication key across chunk dicts."""
    return (
        chunk.get("document_id"),
        chunk.get("chunk_id") or tuple(chunk.get("page_numbers") or []),
        (chunk.get("text") or "")[:80],
    )


def _score_chunk_for_query(chunk: dict, query: str) -> float:
    """Lightweight lexical overlap score to pick the most relevant chunk from prior docs."""
    terms = {w.lower() for w in query.split() if len(w) > 2}
    if not terms:
        return 0.0
    haystack = f"{chunk.get('document_id', '')} {chunk.get('document_name', '')} {chunk.get('text', '')}".lower()
    return float(sum(1 for t in terms if t in haystack))



def _tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())


def _is_greeting_or_meta(text: str) -> bool:
    cleaned = re.sub(r"[^\w\s]", "", text.strip().lower())
    return cleaned in GREETING_PATTERNS


def _detect_target_products(text: str) -> set[str]:
    lowered = text.lower()
    targets: set[str] = set()
    if re.search(r"\bproduct\s+alpha\b|\balpha\b", lowered):
        targets.add("Product Alpha")
    if re.search(r"\bproduct\s+beta\b|\bbeta\b", lowered):
        targets.add("Product Beta")
    if re.search(r"\bproduct\s+gamma\b|\bgamma\b", lowered):
        targets.add("Product Gamma")
    return targets


@dataclass
class V3RAGPipeline:
    chroma_dir: Path = CHROMA_DIR
    chunks_file: Path = CHUNKS_FILE
    collection_name: str = COLLECTION_NAME
    embedding_model_name: str = EMBEDDING_MODEL_NAME
    llm_model_name: str = LLM_MODEL_NAME
    default_top_k: int = DEFAULT_TOP_K
    candidate_pool_k: int = CANDIDATE_POOL_K
    max_chunks_per_doc: int = MAX_CHUNKS_PER_DOC
    max_history_turns: int = MAX_HISTORY_TURNS
    min_dense_similarity: float = MIN_DENSE_SIMILARITY
    min_bm25_score: float = MIN_BM25_SCORE
    embedder: SentenceTransformer = field(init=False)
    collection: Any = field(init=False)
    corpus_chunks: list[dict[str, Any]] = field(init=False)
    chunk_by_id: dict[str, dict[str, Any]] = field(init=False)
    bm25: BM25Okapi = field(init=False)

    def __post_init__(self) -> None:
        self.embedder = SentenceTransformer(self.embedding_model_name, device="cpu")
        client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = client.get_collection(name=self.collection_name)

        self.corpus_chunks = []
        self.chunk_by_id = {}
        with self.chunks_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self.corpus_chunks.append(rec)
                self.chunk_by_id[rec["chunk_id"]] = rec

        tokenized_corpus = [
            _tokenize_for_bm25(
                f"{c.get('document_id', '')} {c.get('document_name', '')} {c.get('product', '')} {c.get('text', '')}"
            )
            for c in self.corpus_chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, question: str, top_k: int | None = None) -> tuple[list[dict[str, Any]], bool]:
        k = top_k or self.default_top_k
        pool_k = max(self.candidate_pool_k, k * 3)

        # 1. Dense Vector Search
        q_emb = self.embedder.encode([question], normalize_embeddings=True).tolist()[0]
        dense_res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=pool_k,
            include=["distances"],
        )
        dense_ids: list[str] = dense_res["ids"][0]
        dense_dists: list[float] = dense_res["distances"][0]
        dense_rank_map: dict[str, int] = {}
        dense_sim_map: dict[str, float] = {}
        for rank, (cid, dist) in enumerate(zip(dense_ids, dense_dists), start=1):
            dense_rank_map[cid] = rank
            dense_sim_map[cid] = round(1.0 - float(dist), 4)

        # 2. Sparse Lexical Search (BM25)
        q_tokens = _tokenize_for_bm25(question)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(self.corpus_chunks)
        ranked_bm25_indices = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:pool_k]

        bm25_rank_map: dict[str, int] = {}
        bm25_score_map: dict[str, float] = {}
        for rank, idx in enumerate(ranked_bm25_indices, start=1):
            score = float(bm25_scores[idx])
            if score > 0.0:
                cid = self.corpus_chunks[idx]["chunk_id"]
                bm25_rank_map[cid] = rank
                bm25_score_map[cid] = round(score, 4)

        # 3. Minimum Relevance Gate
        best_dense_sim = max(dense_sim_map.values(), default=0.0)
        best_bm25_score = max(bm25_score_map.values(), default=0.0)
        if best_dense_sim < self.min_dense_similarity and best_bm25_score < self.min_bm25_score:
            return [], False

        # 4. Reciprocal Rank Fusion (RRF) + Lexical / Product Reranking
        candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
        target_products = _detect_target_products(question)
        query_token_set = set(q_tokens)

        scored_candidates: list[tuple[float, str]] = []
        for cid in candidate_ids:
            rec = self.chunk_by_id.get(cid)
            if not rec:
                continue

            rrf_score = 0.0
            if cid in dense_rank_map:
                rrf_score += 1.0 / (RRF_K + dense_rank_map[cid])
            if cid in bm25_rank_map:
                rrf_score += 1.0 / (RRF_K + bm25_rank_map[cid])

            chunk_tokens = set(
                _tokenize_for_bm25(f"{rec.get('document_id', '')} {rec.get('text', '')}")
            )
            overlap_ratio = (
                len(query_token_set & chunk_tokens) / max(len(query_token_set), 1)
                if query_token_set
                else 0.0
            )
            rerank_score = rrf_score + (0.015 * overlap_ratio)

            chunk_product = rec.get("product", "")
            if len(target_products) == 1 and chunk_product in {
                "Product Alpha",
                "Product Beta",
                "Product Gamma",
            }:
                if chunk_product in target_products:
                    rerank_score += 0.008
                else:
                    rerank_score -= 0.010

            scored_candidates.append((rerank_score, cid))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        # 5. Diversity-Aware Top-K Selection (max 2 chunks per document)
        final_chunks: list[dict[str, Any]] = []
        doc_counts: dict[str, int] = defaultdict(int)
        for rerank_score, cid in scored_candidates:
            rec = self.chunk_by_id[cid]
            doc_id = rec.get("document_id", "unknown")
            if doc_counts[doc_id] >= self.max_chunks_per_doc:
                continue
            doc_counts[doc_id] += 1
            final_chunks.append(
                {
                    "chunk_id": cid,
                    "document_id": doc_id,
                    "document_name": rec.get("document_name", ""),
                    "doc_type": rec.get("doc_type", ""),
                    "product": rec.get("product", ""),
                    "section_heading": rec.get("section_heading", ""),
                    "page_numbers": rec.get("page_numbers", ""),
                    "text": rec.get("text", ""),
                    "dense_similarity": dense_sim_map.get(cid),
                    "bm25_score": bm25_score_map.get(cid),
                    "rerank_score": round(rerank_score, 6),
                }
            )
            if len(final_chunks) >= k:
                break

        return final_chunks, True

    def query(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()

        if _is_greeting_or_meta(question):
            t_llm0 = time.perf_counter()
            resp = chat(
                model=self.llm_model_name,
                messages=[
                    {"role": "system", "content": V3_SYSTEM_PROMPT},
                    {"role": "user", "content": f"/no_think\n{question}"},
                ],
                think= False,
                options={"temperature": 0.1, "num_predict": 200, "num_ctx": 10000},
            )
            llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return {
                "version": "V3",
                "question": question,
                "is_in_domain": True,
                "answer": re.sub(r"<think>.*?</think>", "", resp.message.content or "", flags=re.DOTALL).strip(),
                "retrieved_chunks": [],
                "latency_ms": {
                    "retrieval_ms": 0.0,
                    "llm_ms": llm_ms,
                    "total_ms": total_ms,
                },
                "token_usage": {
                    "prompt_tokens": getattr(resp, "prompt_eval_count", None),
                    "completion_tokens": getattr(resp, "eval_count", None),
                    "total_tokens": (getattr(resp, "prompt_eval_count", 0) or 0)
                    + (getattr(resp, "eval_count", 0) or 0),
                    "stop_reason": getattr(resp, "done_reason", None),
                },
            }

        t_ret0 = time.perf_counter()
        chunks, is_in_domain = self.retrieve(question=question, top_k=top_k)
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        context_blocks: list[str] = []
        for c in chunks:
            header = (
                f"[Document ID: {c['document_id']} | Title: {c['document_name']} | "
                f"Pages: {c['page_numbers']}]"
            )
            context_blocks.append(f"{header}\n{c['text']}")

        context_text = (
            "\n\n---\n\n".join(context_blocks)
            if context_blocks
            else "(No relevant Wel Com repository documents matched this query—treat as out-of-scope.)"
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": V3_SYSTEM_PROMPT}]
        if chat_history:
            for turn in chat_history[-(self.max_history_turns * 2) :]:
                role = turn.get("role", "user")
                content = turn.get("content", "").strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        messages.append(
            {
                "role": "user",
                "content": f"/no_think\nRETRIEVED CONTEXT:\n{context_text}\n\nADVISOR QUESTION:\n{question}",
            }
        )

        t_llm0 = time.perf_counter()
        resp = chat(
            model=self.llm_model_name,
            messages=messages,
            think=False,
            options={
                "temperature": 0.1,
                "num_predict": 520,
                "num_ctx": 10000,
            },
        )
        llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        answer_text = re.sub(r"<think>.*?</think>", "", resp.message.content or "", flags=re.DOTALL).strip()

        prompt_tokens = getattr(resp, "prompt_eval_count", None)
        completion_tokens = getattr(resp, "eval_count", None)

        return {
            "version": "V3",
            "question": question,
            "is_in_domain": is_in_domain,
            "answer": answer_text,
            "retrieved_chunks": chunks,
            "latency_ms": {
                "retrieval_ms": retrieval_ms,
                "llm_ms": llm_ms,
                "total_ms": total_ms,
            },
            "token_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": (prompt_tokens or 0) + (completion_tokens or 0),
                "stop_reason": getattr(resp, "done_reason", None),
            },
        }


# Inside V3RAGPipeline:
    def stream_query(self, question: str, history: list[dict[str, str]] | None = None, previous_doc_ids: list[str] | None = None,
        client_context: str | None = None, client_filename: str | None = None,) -> Generator[dict[str, Any], None, None]:
        settings = get_settings()
        t0 = time.perf_counter()

        search_query = contextualize_query(question, history, self.llm_model_name, client_filename=client_filename)
        # 1. Retrieve & gate
        retrieval_out = self.retrieve(search_query, top_k=settings.TOP_K)
        if isinstance(retrieval_out, dict):
            chunks = retrieval_out.get("chunks", [])
            abstained = bool(retrieval_out.get("abstained", False))
        elif isinstance(retrieval_out, (tuple, list)):
            chunks = retrieval_out[0] if retrieval_out else []
            abstained = bool(retrieval_out[1]) if len(retrieval_out) > 1 and isinstance(retrieval_out[1], bool) else False
        else:
            chunks = retrieval_out or []
            abstained = False

        if not abstained and previous_doc_ids:
            chunks = self._carry_forward_doc_chunks(
                chunks=chunks,
                search_query=search_query,
                previous_doc_ids=previous_doc_ids,
                top_k=settings.TOP_K,
                max_carry=2,
            )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

        sources_payload = [
            {
                "document_id": c["document_id"],
                "document_name": c["document_name"],
                "page_numbers": c["page_numbers"],
                "dense_sim": c.get("dense_sim"),
                "bm25_score": c.get("bm25_score"),
            }
            for c in chunks
        ]
        yield {"type": "sources", "sources": sources_payload,"resolved_query": search_query, "retrieval_ms": retrieval_ms}

        # 2. Out-of-scope / empty-context fast abstention
        if not chunks:
            abstention = (
                "I am designed specifically to assist with Wel Com Wealth Management "
                "products, policies, and advisory workflows. Please ask a question related "
                "to Wel Com Wealth Management products or internal policies."
            )
            yield {"type": "token", "content": abstention}
            yield {
                "type": "done",
                "abstained": True,
                "retrieval_ms": retrieval_ms,
                "llm_ms": 0.0,
            }
            return

        # 3. Build grounded prompt & stream from Ollama
        context_blocks = [
            f"[Document ID: {c['document_id']} | Title: {c['document_name']} | Pages: {c['page_numbers']}]\n{c['text']}"
            for c in chunks
        ]
        client_block = ""
        if client_context and client_context.strip():
            label = client_filename or "Uploaded Client Document"
            client_block = f"CLIENT PROFILE DOCUMENT ({label}):\n{client_context.strip()}\n\n"

        user_prompt = (
            f"{client_block}"
            f"CONTEXT:\n{chr(10).join(context_blocks)}\n\n"
            f"ADVISOR QUESTION:\n{question}"
        )

        t_llm = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        done_reason: str | None = None
        messages = [{"role": "system", "content": V3_SYSTEM_PROMPT}]
        if history:
            for turn in history[-4:]:
                if turn.get("role") in ("user", "assistant") and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_prompt})
        stream = ollama.chat(
            model=self.llm_model_name,
            messages=messages,
            stream=True,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            options={
                "num_ctx": settings.NUM_CTX,
                "num_predict": settings.NUM_PREDICT,
                "temperature": settings.TEMPERATURE,
            },
        )

        for chunk in stream:
            # Support both dict-like and typed response objects across SDK versions
            msg = chunk.get("message") if isinstance(chunk, dict) else getattr(chunk, "message", None)
            if isinstance(msg, dict):
                token = msg.get("content", "")
            else:
                token = getattr(msg, "content", "") if msg is not None else ""

            if token:
                yield {"type": "token", "content": token}

            is_done = chunk.get("done") if isinstance(chunk, dict) else getattr(chunk, "done", False)
            if is_done:
                p_count = (
                    chunk.get("prompt_eval_count")
                    if isinstance(chunk, dict)
                    else getattr(chunk, "prompt_eval_count", 0)
                )
                e_count = (
                    chunk.get("eval_count")
                    if isinstance(chunk, dict)
                    else getattr(chunk, "eval_count", 0)
                )
                reason = (
                    chunk.get("done_reason")
                    if isinstance(chunk, dict)
                    else getattr(chunk, "done_reason", None)
                )
                prompt_tokens = int(p_count or 0)
                completion_tokens = int(e_count or 0)
                done_reason = reason

        llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)
        yield {
            "type": "done",
            "abstained": False,
            "done_reason": done_reason,
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,
            "token_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    def _carry_forward_doc_chunks(
        self,
        chunks: list[dict],
        search_query: str,
        previous_doc_ids: list[str] | None,
        top_k: int,
        max_carry: int = 2,
    ) -> list[dict]:
        if not previous_doc_ids or not chunks:
            return chunks[:top_k]

        prior_set = set(previous_doc_ids)
        existing_keys = {_chunk_key(c) for c in chunks}
        present_doc_ids = {c.get("document_id") for c in chunks}

        # Only carry forward if none of the prior turn's docs made the current retrieval set
        if present_doc_ids & prior_set:
            return chunks[:top_k]

        # Collect candidate chunks belonging to previous_doc_ids from self.chunks (or corpus attribute)
        corpus = getattr(self, "corpus_chunks", None) or getattr(self, "chunks", None) or []
        candidates = [c for c in corpus if c.get("document_id") in prior_set]
        if not candidates:
            return chunks[:top_k]

        candidates.sort(key=lambda c: _score_chunk_for_query(c, search_query), reverse=True)

        carried: list[dict] = []
        for cand in candidates:
            key = _chunk_key(cand)
            if key not in existing_keys:
                existing_keys.add(key)
                carried.append(cand)
                if len(carried) >= max_carry:
                    break

        if not carried:
            return chunks[:top_k]

        # Replace lowest-ranked tail chunks so total chunk count stays <= top_k
        keep_from_primary = max(0, top_k - len(carried))
        return chunks[:keep_from_primary] + carried