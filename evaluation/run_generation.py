import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.v1_pipeline import V1RAGPipeline
from app.rag.v2_pipeline import V2RAGPipeline
from app.rag.v3_pipeline import V3RAGPipeline
from app.rag.v4_pipeline import V4RAGPipeline



TEST_CASES_FILE = PROJECT_ROOT / "evaluation" / "test_cases_2.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def compute_retrieval_metrics(
    retrieved_doc_ids: list[str], expected_doc_ids: list[str]
) -> dict[str, float | None]:
    if not expected_doc_ids:
        return {"hit_at_k": None, "recall_at_k": None, "mrr": None}

    expected_set = set(expected_doc_ids)
    ranked_unique_docs: list[str] = []
    seen: set[str] = set()
    for d in retrieved_doc_ids:
        if d not in seen:
            seen.add(d)
            ranked_unique_docs.append(d)

    hits = [d for d in ranked_unique_docs if d in expected_set]
    hit_at_k = 1.0 if hits else 0.0
    recall_at_k = round(len(hits) / len(expected_set), 4)

    rr = 0.0
    for idx, d in enumerate(ranked_unique_docs, start=1):
        if d in expected_set:
            rr = round(1.0 / idx, 4)
            break

    return {"hit_at_k": hit_at_k, "recall_at_k": recall_at_k, "mrr": rr}


def build_pipeline(version: str):
    v = version.lower()
    if v == "v1":
        return V1RAGPipeline(default_top_k=7), 7
    if v == "v2":
        return V2RAGPipeline(default_top_k=7), 7
    if v == "v3":
        return V3RAGPipeline(default_top_k=15), 15
    if v == "v4":
        return V4RAGPipeline(default_top_k=7), 7
    raise ValueError(f"Unsupported version: {version}. Choose 'v1' or 'v2'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Run RAG Retrieval + Generation")
    parser.add_argument("--version", required=True, choices=["v1", "v2","v3","v4"], help="RAG pipeline version")
    args = parser.parse_args()

    version_tag = args.version.lower()
    with TEST_CASES_FILE.open("r", encoding="utf-8") as f:
        test_cases: list[dict[str, Any]] = json.load(f)

    pipeline, top_k = build_pipeline(version_tag)

    print(f"[{version_tag.upper()}] Warming up generator model in Ollama...")
    _ = pipeline.query("Hi")
    print(f"[{version_tag.upper()}] Running {len(test_cases)} test cases (top_k={top_k})...\n")

    records: list[dict[str, Any]] = []
    for case in test_cases:
        tc_id = case["id"]
        q = case["question"]
        out = pipeline.query(question=q, chat_history=None, top_k=top_k)

        retrieved_doc_ids = [c["document_id"] for c in out["retrieved_chunks"]]
        ret_metrics = compute_retrieval_metrics(retrieved_doc_ids, case["expected_doc_ids"])

        print(
            f"[DONE] {tc_id} ({case['difficulty']}) | "
            f"Hit@{top_k}={ret_metrics['hit_at_k']} | "
            f"Recall@{top_k}={ret_metrics['recall_at_k']} | "
            f"MRR={ret_metrics['mrr']} | "
            f"Latency={out['latency_ms']['total_ms']}ms"
        )

        records.append(
            {
                "id": tc_id,
                "difficulty": case["difficulty"],
                "category": case["category"],
                "question": q,
                "expected_doc_ids": case["expected_doc_ids"],
                "ground_truth": case["ground_truth"],
                "retrieved_doc_ids": list(dict.fromkeys(retrieved_doc_ids)),
                "retrieved_chunks": [
                    {
                        "chunk_id": c["chunk_id"],
                        "document_id": c["document_id"],
                        "document_name": c["document_name"],
                        "page_numbers": c["page_numbers"],
                        "text": c["text"],
                    }
                    for c in out["retrieved_chunks"]
                ],
                "retrieval_metrics": ret_metrics,
                "generated_answer": out["answer"],
                "latency_ms": out["latency_ms"],
                "token_usage": out["token_usage"],
            }
        )

    in_domain = [r["retrieval_metrics"] for r in records if r["retrieval_metrics"]["recall_at_k"] is not None]
    retrieval_summary = {
        "version": version_tag.upper(),
        "top_k": top_k,
        "total_cases": len(records),
        "avg_hit_rate_at_k": round(sum(m["hit_at_k"] for m in in_domain) / len(in_domain), 4),
        "avg_recall_at_k": round(sum(m["recall_at_k"] for m in in_domain) / len(in_domain), 4),
        "avg_mrr": round(sum(m["mrr"] for m in in_domain) / len(in_domain), 4),
        "avg_retrieval_ms": round(sum(r["latency_ms"]["retrieval_ms"] for r in records) / len(records), 2),
        "avg_total_latency_ms": round(sum(r["latency_ms"]["total_ms"] for r in records) / len(records), 2),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{version_tag}_with_new model_k15.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump({"retrieval_summary": retrieval_summary, "predictions": records}, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 55)
    print(f"{version_tag.upper()} GENERATION & RETRIEVAL SAVED")
    print("=" * 55)
    print(f"Hit Rate@{top_k} : {retrieval_summary['avg_hit_rate_at_k']*100:.1f}%")
    print(f"Recall@{top_k}   : {retrieval_summary['avg_recall_at_k']*100:.1f}%")
    print(f"MRR        : {retrieval_summary['avg_mrr']:.4f}")
    print(f"Output     : {out_file}")


if __name__ == "__main__":
    main()