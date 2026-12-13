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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "datasets" / "chroma_db"
CHUNKS_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunks.jsonl"
COLLECTION_NAME = "wealthmind_v1"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
LLM_MODEL_NAME = "wealthmind-qwen3"

DEFAULT_TOP_K = 5
CANDIDATE_POOL_K = 15
RRF_K = 60
MAX_CHUNKS_PER_DOC = 2
MAX_HISTORY_TURNS = 4
MAX_REPAIRS = 1

# Minimum Relevance Gate thresholds (corpus-agnostic signal floor)
MIN_DENSE_SIMILARITY = 0.42
MIN_BM25_SCORE = 2.5

DOC_ID_PATTERN = re.compile(r"\bWM-[A-Z]+-\d+\b")
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?%?(?![A-Za-z0-9_])")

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

V4_SYSTEM_PROMPT = """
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
   - WHOLE-CONTEXT VERIFICATION RULE: Read ALL retrieved chunks completely before concluding that any rule, threshold, or figure is unspecified. If one chunk references detailed terms or rules and another retrieved chunk states those exact terms, present them directly as authoritative facts rather than claiming they are absent or hedging them as mere examples.
   - CONSISTENT STRUCTURE: State the primary rule or answer directly and unambiguously first, then state any formal conditions, exceptions, or escalation rules supported by the retrieved context without contradicting your opening statement.
   - CITATION DISCIPLINE: When citing a document ID (such as WM-XXX-NNN), cite only IDs that appear in the retrieved context.
   - STRICT GROUNDING: Answer only the advisor's specific question using facts supported by the retrieved context. Do not invent numbers, timelines, or charges, and do not apply one product's rules to another product. If a detail is genuinely absent across all retrieved chunks, state clearly that it is not specified in the repository documents.
   - Frame guidance as decision-support for advisor review—never claim autonomous approval or execution.
""".strip()

V4_REPAIR_PROMPT = """
You are a strict answer verifier and editor for Wel Com Wealth Management's WealthMind assistant.
A draft answer was flagged by deterministic quality checks. Produce a corrected, concise, self-consistent final answer using ONLY the provided Retrieved Context.

Rules for the corrected answer:
- Resolve every flagged issue completely.
- Never contradict yourself within the answer (do not say both that something is permitted and disallowed without clear, non-conflicting scope, and do not claim a fact is "not specified" while stating its exact value).
- Include only document IDs that appear in the Retrieved Context.
- Include only numbers, percentages, and timelines that are supported by the Retrieved Context.
- Do not mix another product's rules into a single-product question unless explicitly required.
- Output ONLY the corrected final answer.
""".strip()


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


def _clean_llm_output(raw: str) -> str:
    return re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()


def verify_draft(
    question: str,
    draft: str,
    chunks: list[dict[str, Any]],
) -> list[str]:
    """
    General, corpus-agnostic deterministic checks run outside the LLM.
    Returns a list of human-readable issue descriptions; empty list means clean.
    """
    issues: list[str] = []
    if not draft.strip():
        issues.append("Empty response generated.")
        return issues

    lower_draft = draft.lower()
    context_text = "\n".join(c.get("text", "") for c in chunks)
    lower_context = context_text.lower()
    retrieved_doc_ids = {c.get("document_id", "") for c in chunks if c.get("document_id")}

    # 1. Self-contradiction / non-specified vs. present-value conflict
    has_not_specified = bool(
        re.search(r"\b(not specified|not provided|not mentioned|unspecified)\b", lower_draft)
    )
    has_example_hedge = bool(re.search(r"\b(e\.g\.|for example|such as)\b", lower_draft))
    if has_not_specified and has_example_hedge:
        issues.append(
            "Answer claims information is unspecified while simultaneously providing examples/figures."
        )

    # Direct yes/no reversal in close proximity on the same answer
    starts_yes = bool(re.match(r"^\s*(\*\*)?yes\b", lower_draft))
    starts_no = bool(re.match(r"^\s*(\*\*)?no\b", lower_draft))
    if starts_yes and re.search(
        r"\b(cannot override|must not override|not permitted|not allowed|do not override)\b",
        lower_draft,
    ):
        issues.append(
            "Answer opens with 'Yes' but states override/action is not permitted or cannot be done."
        )
    if starts_no and re.search(
        r"\b(yes,\s*(you|an advisor|advisors)?\s*(may|can)\b|\bmay be overridden\b)",
        lower_draft,
    ):
        issues.append(
            "Answer opens with 'No' but later states the action may be permitted or overridden."
        )

    # 2. Cited document IDs must come from retrieved chunks
    cited_doc_ids = set(DOC_ID_PATTERN.findall(draft))
    invalid_citations = sorted(doc_id for doc_id in cited_doc_ids if doc_id not in retrieved_doc_ids)
    if invalid_citations:
        issues.append(
            f"Cited document IDs not present in retrieved context: {', '.join(invalid_citations)}."
        )

    # 3. Single-product question should not bleed another product's name into the answer
    question_products = _detect_target_products(question)
    if len(question_products) == 1:
        draft_products = _detect_target_products(draft)
        leaked_products = sorted(p for p in draft_products if p not in question_products)
        if leaked_products:
            issues.append(
                f"Single-product query about {next(iter(question_products))} mentions other product(s): {', '.join(leaked_products)}."
            )

    # 4. Percentage / numeric grounding check against retrieved context
    draft_numbers = set(NUMBER_PATTERN.findall(draft))
    context_numbers = set(NUMBER_PATTERN.findall(context_text))
    question_numbers = set(NUMBER_PATTERN.findall(question))
    ungrounded_numbers = sorted(
        num
        for num in draft_numbers
        if num.endswith("%")
        and num not in context_numbers
        and num not in question_numbers
        and num.lower() not in lower_context
    )
    if ungrounded_numbers:
        issues.append(
            f"Percentage values not found in retrieved context: {', '.join(ungrounded_numbers)}."
        )

    return issues


@dataclass
class V4RAGPipeline:
    chroma_dir: Path = CHROMA_DIR
    chunks_file: Path = CHUNKS_FILE
    collection_name: str = COLLECTION_NAME
    embedding_model_name: str = EMBEDDING_MODEL_NAME
    llm_model_name: str = LLM_MODEL_NAME
    default_top_k: int = DEFAULT_TOP_K
    candidate_pool_k: int = CANDIDATE_POOL_K
    max_chunks_per_doc: int = MAX_CHUNKS_PER_DOC
    max_history_turns: int = MAX_HISTORY_TURNS
    max_repairs: int = MAX_REPAIRS
    min_dense_similarity: float = MIN_DENSE_SIMILARITY
    min_bm25_score: float = MIN_BM25_SCORE
    embedder: SentenceTransformer = field(init=False)
    collection: Any = field(init=False)
    corpus_chunks: list[dict[str, Any]] = field(init=False)
    chunk_by_id: dict[str, dict[str, Any]] = field(init=False)
    bm25: BM25Okapi = field(init=False)

    def __post_init__(self) -> None:
        self.embedder = SentenceTransformer(self.embedding_model_name)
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

    def _repair_answer(
        self,
        question: str,
        context_text: str,
        draft: str,
        issues: list[str],
    ) -> tuple[str, Any]:
        repair_user_msg = (
            f"/no_think\n"
            f"RETRIEVED CONTEXT:\n{context_text}\n\n"
            f"ADVISOR QUESTION:\n{question}\n\n"
            f"DRAFT ANSWER:\n{draft}\n\n"
            f"DETECTED ISSUES:\n- " + "\n- ".join(issues) + "\n\n"
            f"CORRECTED FINAL ANSWER:"
        )
        resp = chat(
            model=self.llm_model_name,
            messages=[
                {"role": "system", "content": V4_REPAIR_PROMPT},
                {"role": "user", "content": repair_user_msg},
            ],
            options={"temperature": 0.0, "num_predict": 520, "num_ctx": 4096},
        )
        return _clean_llm_output(resp.message.content or ""), resp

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
                    {"role": "system", "content": V4_SYSTEM_PROMPT},
                    {"role": "user", "content": f"/no_think\n{question}"},
                ],
                options={"temperature": 0.1, "num_predict": 200, "num_ctx": 4096},
            )
            llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            p_tok = getattr(resp, "prompt_eval_count", 0) or 0
            c_tok = getattr(resp, "eval_count", 0) or 0
            return {
                "version": "V4",
                "question": question,
                "is_in_domain": True,
                "answer": _clean_llm_output(resp.message.content or ""),
                "retrieved_chunks": [],
                "verification": {
                    "issues_found": [],
                    "repair_triggered": False,
                    "repairs_executed": 0,
                },
                "latency_ms": {
                    "retrieval_ms": 0.0,
                    "llm_ms": llm_ms,
                    "repair_ms": 0.0,
                    "total_ms": total_ms,
                },
                "token_usage": {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                    "stop_reason": getattr(resp, "done_reason", None),
                },
            }

        # Step 1: Hybrid Retrieval + Relevance Gate
        t_ret0 = time.perf_counter()
        chunks, is_in_domain = self.retrieve(question=question, top_k=top_k)
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        # Step 2: Assemble Grounded Context
        context_blocks: list[str] = []
        for idx, c in enumerate(chunks, start=1):
            header = (
                f"[Source {idx}: {c['document_id']} | {c['document_name']} | "
                f"Pages: {c['page_numbers']}]"
            )
            context_blocks.append(f"{header}\n{c['text']}")

        context_text = (
            "\n\n---\n\n".join(context_blocks)
            if context_blocks
            else "(No relevant Wel Com repository documents matched this query—treat as out-of-scope.)"
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": V4_SYSTEM_PROMPT}]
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

        # Step 3: Draft Generation
        t_llm0 = time.perf_counter()
        draft_resp = chat(
            model=self.llm_model_name,
            messages=messages,
            options={
                "temperature": 0.1,
                "num_predict": 520,
                "num_ctx": 4096,
            },
        )
        llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
        answer_text = _clean_llm_output(draft_resp.message.content or "")

        total_prompt_tokens = getattr(draft_resp, "prompt_eval_count", 0) or 0
        total_completion_tokens = getattr(draft_resp, "eval_count", 0) or 0
        stop_reason = getattr(draft_resp, "done_reason", None)

        # Step 4: Outside-Model Deterministic Verification + Single-Pass Repair
        issues = verify_draft(question=question, draft=answer_text, chunks=chunks) if is_in_domain else []
        repair_triggered = False
        repairs_executed = 0
        repair_ms = 0.0

        if issues and self.max_repairs > 0:
            repair_triggered = True
            repairs_executed = 1
            t_rep0 = time.perf_counter()
            answer_text, repair_resp = self._repair_answer(
                question=question,
                context_text=context_text,
                draft=answer_text,
                issues=issues,
            )
            repair_ms = round((time.perf_counter() - t_rep0) * 1000.0, 2)
            total_prompt_tokens += getattr(repair_resp, "prompt_eval_count", 0) or 0
            total_completion_tokens += getattr(repair_resp, "eval_count", 0) or 0
            stop_reason = getattr(repair_resp, "done_reason", stop_reason)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return {
            "version": "V4",
            "question": question,
            "is_in_domain": is_in_domain,
            "answer": answer_text,
            "retrieved_chunks": chunks,
            "verification": {
                "issues_found": issues,
                "repair_triggered": repair_triggered,
                "repairs_executed": repairs_executed,
            },
            "latency_ms": {
                "retrieval_ms": retrieval_ms,
                "llm_ms": llm_ms,
                "repair_ms": repair_ms,
                "total_ms": total_ms,
            },
            "token_usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "stop_reason": stop_reason,
            },
        }