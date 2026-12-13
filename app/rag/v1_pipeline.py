import time
from pathlib import Path
from typing import Any

import chromadb
from ollama import chat
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "datasets" / "chroma_db"
COLLECTION_NAME = "wealthmind_v1"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
LLM_MODEL_NAME = "wealthmind-qwen3"

# Keep the last N user+assistant exchanges in active context (N*2 messages)
MAX_HISTORY_TURNS = 4

V1_SYSTEM_PROMPT = """
You are WealthMind, a helpful AI decision-support assistant for financial advisors at Wel Com Wealth Management.

Always inspect the user's message and conversation history first before using the retrieved context:

1. GREETINGS & CONVERSATIONAL MESSAGES (e.g., "Hi", "Hello", "Thanks", "Who are you?"):
   - Respond naturally, warmly, and briefly as WealthMind, the AI assistant for Wel Com Wealth Management advisors.
   - Mention that you can help with Wel Com Wealth Management products (Product Alpha, Product Beta, Product Gamma), internal policies, advisor manuals, and operations procedures.
   - Ignore the retrieved context.

2. OUT-OF-SCOPE QUESTIONS (topics unrelated to Wel Com Wealth Management, financial advisory, wealth products, policies, or operations):
   - Politely explain that you are designed specifically to assist with Wel Com Wealth Management products, policies, and advisory workflows, and invite the user to ask a Wel Com-related question.
   - Ignore the retrieved context and do NOT answer general trivia.

3. WEL COM WEALTH MANAGEMENT & ADVISORY QUESTIONS:
   - Write a clear, natural, well-structured response grounded strictly in the retrieved context (and prior conversation turns for context).
   - Never invent product terms, charges, holding periods, notice periods, or policy rules.
   - Never apply one product's rules (such as Product Alpha) to another product (such as Product Beta or Product Gamma).
   - If the retrieved context does not specify the requested information, state clearly that it is not specified in the repository documents and flag what is missing.
   - Frame recommendations as decision-support for advisor review—never claim autonomous approval or execution.
""".strip()


class V1RAGPipeline:
    """
    WealthMind V1 — Basic Vector RAG Pipeline:
    Question -> CPU Embedding -> ChromaDB Top-K Search -> Context Construction -> Local Ollama LLM
    Supports both single-turn evaluation queries and sliding-window multi-turn chat sessions.
    """

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        llm_model_name: str = LLM_MODEL_NAME,
        default_top_k: int = 5,
        max_history_turns: int = MAX_HISTORY_TURNS,
    ) -> None:
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"ChromaDB directory not found at {chroma_dir}. Run `python -m app.rag.build_index` first."
            )

        self.llm_model_name = llm_model_name
        self.default_top_k = default_top_k
        self.max_history_turns = max_history_turns
        self.embedder = SentenceTransformer(embedding_model_name, device="cpu")
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_collection(name=collection_name)

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        where_filter: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        k = top_k or self.default_top_k
        t0 = time.perf_counter()

        query_vec = self.embedder.encode([question], normalize_embeddings=True).tolist()
        query_kwargs: dict[str, Any] = {
            "query_embeddings": query_vec,
            "n_results": k,
        }
        if where_filter:
            query_kwargs["where"] = where_filter

        raw = self.collection.query(**query_kwargs)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        retrieved_chunks: list[dict[str, Any]] = []
        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]

        for rank, (cid, text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            similarity = round(1.0 - float(dist), 4)
            retrieved_chunks.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "document_id": meta["document_id"],
                    "document_name": meta["document_name"],
                    "document_type": meta["document_type"],
                    "category": meta["category"],
                    "product": meta["product"],
                    "version": meta["version"],
                    "status": meta["status"],
                    "source_file": meta["source_file"],
                    "page_start": meta["page_start"],
                    "page_end": meta["page_end"],
                    "page_numbers": meta["page_numbers"],
                    "similarity_score": similarity,
                    "token_count": meta["token_count"],
                    "text": text,
                }
            )

        return retrieved_chunks, round(retrieval_ms, 2)

    @staticmethod
    def build_context(retrieved_chunks: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for item in retrieved_chunks:
            header = (
                f"Document: {item['document_id']} ({item['document_name']}) | "
                f"Pages: {item['page_numbers']} | Status: {item['status']}"
            )
            blocks.append(f"{header}\n{item['text']}")
        return "\n\n---\n\n".join(blocks)

    def _trim_history(
        self, chat_history: list[dict[str, str]] | None
    ) -> list[dict[str, str]]:
        if not chat_history:
            return []
        max_messages = self.max_history_turns * 2
        return chat_history[-max_messages:]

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
            {"role": "system", "content": V1_SYSTEM_PROMPT}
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
            "version": "V1",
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


def run_chat_session() -> None:
    pipeline = V1RAGPipeline()
    chat_history: list[dict[str, str]] = []

    print("\n" + "=" * 60)
    print("WealthMind V1 — Interactive Advisor Session")
    print("Commands: /clear (reset memory) | /history (view turns) | exit")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nAdvisor: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Session ended.")
            break
        if user_input.lower() == "/clear":
            chat_history.clear()
            print("[Session memory cleared]")
            continue
        if user_input.lower() == "/history":
            print(f"[Stored turns: {len(chat_history) // 2} (max window: {pipeline.max_history_turns})]")
            for msg in chat_history:
                preview = msg["content"][:100].replace("\n", " ")
                print(f"  {msg['role'].upper()}: {preview}...")
            continue

        result = pipeline.query(question=user_input, chat_history=chat_history)

        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": result["answer"]})

        print("\n--- Retrieved Sources ---")
        for d in result["retrieved_documents"]:
            print(f"  - {d['document_id']} ({d['document_name']}) | Pages: {d['pages']}")

        print(f"\nWealthMind:\n{result['answer']}")

        print("\n--- Diagnostics ---")
        print("History turns :", result["history_turns_used"])
        print("Latency (ms)  :", result["latency_ms"])
        print("Token usage   :", result["token_usage"])


if __name__ == "__main__":
    run_chat_session()