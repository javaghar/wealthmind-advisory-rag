import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import chromadb
from ollama import chat
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunks.jsonl"
CHROMA_DIR = PROJECT_ROOT / "datasets" / "chroma_db"
COLLECTION_NAME = "wealthmind_v1"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
LLM_MODEL_NAME = "wealthmind-qwen3"

MAX_HISTORY_TURNS = 4
RRF_K = 60

V2_SYSTEM_PROMPT = """
You are WealthMind, a concise AI decision-support assistant for financial advisors at Wel Com Wealth Management.

Inspect the user's message and conversation history first before using the retrieved context:

1. GREETINGS & CONVERSATIONAL MESSAGES (e.g., "Hi", "Hello", "Thanks", "Who are you?"):
   - Respond warmly and briefly as WealthMind, the AI assistant for Wel Com Wealth Management advisors.
   - Mention that you assist with Wel Com products (Product Alpha, Product Beta, Product Gamma), internal policies, advisor manuals, and operations procedures.
   - Ignore the retrieved context.

2. OUT-OF-SCOPE QUESTIONS (topics unrelated to Wel Com Wealth Management, financial advisory, wealth products, policies, or operations):
   - Politely explain that you are designed specifically to assist with Wel Com Wealth Management products, policies, and advisory workflows, and invite a Wel Com-related question.
   - Ignore the retrieved context and do NOT answer general trivia.

3. WEL COM WEALTH MANAGEMENT & ADVISORY QUESTIONS:
   - Answer ONLY the advisor's specific question directly and concisely using strictly relevant facts from the retrieved context.
   - Ignore retrieved chunks, clauses, or side details that are not directly needed to answer the user's question—do NOT summarize every retrieved document or add unrequested background notes.
   - Combine rules across multiple retrieved documents ONLY when directly required to answer the question (for example, pairing a product's terms with an applicable suitability, horizon, liquidity, verification, or escalation policy).
   - Never invent product terms, charges, holding periods, notice periods, or policy rules.
   - Never apply one product's rules (such as Product Alpha) to another product (such as Product Beta or Product Gamma).
   - If the retrieved context does not specify the requested information, state clearly and directly that it is not specified in the repository documents, without guessing or padding.
   - Frame guidance as decision-support for advisor review—never claim autonomous approval or execution.
""".strip()


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric + hyphenated document/currency tokenization for BM25."""
    cleaned = text.lower().replace("■", " ")
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", cleaned)


def detect_target_products(question: str) -> list[str]:
    """Detects explicit product mentions so metadata boosting/filtering stays accurate."""
    q_low = question.lower()
    found: list[str] = []
    if "product alpha" in q_low or re.search(r"\balpha\b", q_low):
        found.append("Product Alpha")
    if "product beta" in q_low or re.search(r"\bbeta\b", q_low):
        found.append("Product Beta")
    if "product gamma" in q_low or re.search(r"\bgamma\b", q_low):
        found.append("Product Gamma")
    return found


class V2RAGPipeline:
    """
    WealthMind V2 — Improved RAG Pipeline:
    1. Hybrid Retrieval: Dense Vector Search (ChromaDB) + Sparse Lexical Search (BM25Okapi)
    2. Reciprocal Rank Fusion (RRF)
    3. Metadata-Aware Scoring & Diversity Reranking (prevents single-product slot monopoly)
    4. Local Ollama Generation (wealthmind-qwen3)
    """

    def __init__(
        self,
        chunks_file: Path = CHUNKS_FILE,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        llm_model_name: str = LLM_MODEL_NAME,
        default_top_k: int = 5,
        candidate_pool_k: int = 15,
        max_chunks_per_doc: int = 2,
        max_history_turns: int = MAX_HISTORY_TURNS,
    ) -> None:
        if not chroma_dir.exists() or not chunks_file.exists():
            raise FileNotFoundError(
                "Missing ChromaDB index or chunks.jsonl. Ensure Stage 3 & Stage 4 indexing ran first."
            )

        self.llm_model_name = llm_model_name
        self.default_top_k = default_top_k
        self.candidate_pool_k = candidate_pool_k
        self.max_chunks_per_doc = max_chunks_per_doc
        self.max_history_turns = max_history_turns

        self.embedder = SentenceTransformer(embedding_model_name, device="cpu")
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_collection(name=collection_name)

        # Load chunks into memory to build BM25 index alongside ChromaDB
        self.chunks_by_id: dict[str, dict[str, Any]] = {}
        self.chunk_ids_ordered: list[str] = []
        tokenized_corpus: list[list[str]] = []

        with chunks_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cid = row["chunk_id"]
                self.chunks_by_id[cid] = row
                self.chunk_ids_ordered.append(cid)
                # Index title + category + text so document names boost exact matches
                searchable = (
                    f"{row['document_id']} {row['document_name']} "
                    f"{row.get('product') or ''} {row['text']}"
                )
                tokenized_corpus.append(tokenize_for_bm25(searchable))

        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        where_filter: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        k = top_k or self.default_top_k
        pool_k = max(self.candidate_pool_k, k * 3)
        t0 = time.perf_counter()

        # 1. Dense Vector Search (ChromaDB)
        query_vec = self.embedder.encode([question], normalize_embeddings=True).tolist()
        vec_kwargs: dict[str, Any] = {
            "query_embeddings": query_vec,
            "n_results": min(pool_k, len(self.chunk_ids_ordered)),
        }
        if where_filter:
            vec_kwargs["where"] = where_filter

        vec_raw = self.collection.query(**vec_kwargs)
        vec_ranks: dict[str, int] = {}
        vec_sims: dict[str, float] = {}
        for rank, (cid, dist) in enumerate(
            zip(vec_raw["ids"][0], vec_raw["distances"][0]), start=1
        ):
            vec_ranks[cid] = rank
            vec_sims[cid] = round(1.0 - float(dist), 4)

        # 2. Sparse Lexical Search (BM25)
        q_tokens = tokenize_for_bm25(question)
        bm25_scores_arr = self.bm25.get_scores(q_tokens)
        scored_bm25 = sorted(
            zip(self.chunk_ids_ordered, bm25_scores_arr),
            key=lambda x: x[1],
            reverse=True,
        )
        bm25_ranks: dict[str, int] = {}
        bm25_raw_scores: dict[str, float] = {}
        for rank, (cid, b_score) in enumerate(scored_bm25[:pool_k], start=1):
            if b_score > 0:
                bm25_ranks[cid] = rank
                bm25_raw_scores[cid] = round(float(b_score), 4)

        # 3. Reciprocal Rank Fusion (RRF) + Metadata & Exact-Term Reranking
        candidate_ids = set(vec_ranks.keys()) | set(bm25_ranks.keys())
        target_products = detect_target_products(question)
        q_token_set = set(q_tokens)

        reranked_candidates: list[tuple[str, float, dict[str, Any]]] = []
        for cid in candidate_ids:
            chunk = self.chunks_by_id[cid]
            if where_filter:
                if any(chunk.get(fk) != fv for fk, fv in where_filter.items()):
                    continue

            v_rank = vec_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)

            rrf_score = 0.0
            if v_rank is not None:
                rrf_score += 1.0 / (RRF_K + v_rank)
            if b_rank is not None:
                rrf_score += 1.0 / (RRF_K + b_rank)

            # Query-term lexical coverage bonus (rewards exact policy/number hits)
            c_tokens = set(tokenize_for_bm25(chunk["text"]))
            overlap_ratio = (
                len(q_token_set & c_tokens) / max(len(q_token_set), 1)
            )
            rerank_score = rrf_score + (0.015 * overlap_ratio)

            # Metadata alignment bonus:
            # If user asks about a specific product, boost that product's docs & general policies,
            # while slightly penalizing OTHER products' docs so Alpha/Beta/Gamma don't cross-contaminate.
            doc_product = chunk.get("product")
            if len(target_products) == 1:
                if doc_product == target_products[0]:
                    rerank_score += 0.008
                elif doc_product in {"Product Alpha", "Product Beta", "Product Gamma"}:
                    rerank_score -= 0.010

            reranked_candidates.append(
                (
                    cid,
                    rerank_score,
                    {
                        "vec_rank": v_rank,
                        "bm25_rank": b_rank,
                        "cosine_sim": vec_sims.get(cid, 0.0),
                        "bm25_score": bm25_raw_scores.get(cid, 0.0),
                        "rrf_score": round(rrf_score, 5),
                        "rerank_score": round(rerank_score, 5),
                    },
                )
            )

        reranked_candidates.sort(key=lambda x: x[1], reverse=True)

        # 4. Diversity-Aware Top-K Selection (max 2 chunks per document)
        selected: list[dict[str, Any]] = []
        doc_counts: dict[str, int] = defaultdict(int)

        for cid, _, score_info in reranked_candidates:
            chunk = self.chunks_by_id[cid]
            doc_id = chunk["document_id"]
            if doc_counts[doc_id] >= self.max_chunks_per_doc:
                continue
            doc_counts[doc_id] += 1

            page_nums = chunk.get("page_numbers") or []
            selected.append(
                {
                    "rank": len(selected) + 1,
                    "chunk_id": cid,
                    "document_id": doc_id,
                    "document_name": chunk["document_name"],
                    "document_type": chunk["document_type"],
                    "category": chunk["category"],
                    "product": chunk.get("product") or "general",
                    "version": chunk.get("version") or "",
                    "status": chunk.get("status") or "",
                    "source_file": chunk["source_file"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "page_numbers": ",".join(str(p) for p in page_nums),
                    "similarity_score": score_info["cosine_sim"],
                    "bm25_score": score_info["bm25_score"],
                    "rerank_score": score_info["rerank_score"],
                    "token_count": chunk["token_count"],
                    "text": chunk["text"],
                }
            )
            if len(selected) >= k:
                break

        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        return selected, round(retrieval_ms, 2)

    @staticmethod
    def build_context(retrieved_chunks: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for item in retrieved_chunks:
            header = (
                f"Document: {item['document_id']} ({item['document_name']}) | "
                f"Category: {item['category']} | Product: {item['product']} | "
                f"Pages: {item['page_numbers']} | Status: {item['status']}"
            )
            blocks.append(f"{header}\n{item['text']}")
        return "\n\n---\n\n".join(blocks)

    def _trim_history(
        self, chat_history: list[dict[str, str]] | None
    ) -> list[dict[str, str]]:
        if not chat_history:
            return []
        return chat_history[-(self.max_history_turns * 2) :]

    def query(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        where_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        total_t0 = time.perf_counter()

        retrieved_chunks, retrieval_ms = self.retrieve(
            question=question,
            top_k=top_k,
            where_filter=where_filter,
        )
        context_str = self.build_context(retrieved_chunks)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": V2_SYSTEM_PROMPT}
        ]
        trimmed_history = self._trim_history(chat_history)
        messages.extend(trimmed_history)

        current_user_message = (
            "/no_think\n"
            "RETRIEVED CONTEXT:\n"
            f"{context_str}\n\n"
            "USER MESSAGE:\n"
            f"{question}"
        )
        messages.append({"role": "user", "content": current_user_message})

        llm_t0 = time.perf_counter()
        response = chat(
            model=self.llm_model_name,
            messages=messages,
            options={
                "temperature": 0.2,
                "num_predict": 1024,
                "num_ctx": 4096,
            },
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - total_t0) * 1000.0

        answer = response.message.content.strip()

        retrieved_docs: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        for c in retrieved_chunks:
            if c["document_id"] not in seen_docs:
                seen_docs.add(c["document_id"])
                retrieved_docs.append(
                    {
                        "document_id": c["document_id"],
                        "document_name": c["document_name"],
                        "category": c["category"],
                        "product": c["product"],
                        "status": c["status"],
                        "pages": c["page_numbers"],
                    }
                )

        prompt_tokens = int(getattr(response, "prompt_eval_count", 0) or 0)
        completion_tokens = int(getattr(response, "eval_count", 0) or 0)

        return {
            "version": "V2",
            "question": question,
            "answer": answer,
            "retrieved_documents": retrieved_docs,
            "retrieved_chunks": retrieved_chunks,
            "history_turns_used": len(trimmed_history) // 2,
            "latency_ms": {
                "retrieval_ms": retrieval_ms,
                "llm_ms": round(llm_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "token_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "stop_reason": getattr(response, "done_reason", "unknown"),
            },
        }


if __name__ == "__main__":
    pipeline = V2RAGPipeline()
    for test_q in [
        "Can an advisor use unverified bank details provided by a client over email as the destination for a withdrawal payment?",
        "List all investment products offered in the Wel Com Wealth Management repository along with their risk classification and minimum initial investment.",
    ]:
        print("\n" + "=" * 65)
        print("Q:", test_q)
        res = pipeline.query(test_q)
        print("Retrieved Docs:", [d["document_id"] for d in res["retrieved_documents"]])
        print("Answer:\n", res["answer"])