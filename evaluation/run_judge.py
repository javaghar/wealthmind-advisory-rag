import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from ollama import chat
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


class JudgeVerdict(BaseModel):
    factual_correctness: int = Field(ge=1, le=3)
    faithfulness: int = Field(ge=1, le=3)
    answer_relevance: int = Field(ge=1, le=3)
    verdict: Literal["PASS", "FAIL"]
    reason: str


JUDGE_SYSTEM_PROMPT = """
You are an impartial, strict evaluation judge for WealthMind, an AI decision-support assistant for Wel Com Wealth Management advisors.

Compare the Generated Answer against the Ground Truth Reference and Retrieved Context across three metrics on a 1 to 3 scale (where 3 is BEST and 1 is WORST):

1. factual_correctness (1-3):
   - 3: Accurately states all key facts, rules, conditions, and numbers in the Ground Truth Reference without contradiction.
   - 2: Core answer is right, but omits a secondary condition or nuance from the Ground Truth Reference.
   - 1: Factually wrong, contradicts the Ground Truth Reference, or answers an out-of-scope question instead of abstaining.

2. faithfulness (1-3):
   - 3: Every claim, rule, number, and document ID in the Generated Answer is supported by the Retrieved Context (or properly abstains when out-of-scope).
   - 2: Minor unsupported phrasing or slightly imprecise citation, but no fabricated policy rules or numbers.
   - 1: Invents numbers, policy rules, or document IDs not present in the Retrieved Context, or falsely claims stated facts are missing.

3. answer_relevance (1-3):
   - 3: Directly, clearly, and concisely addresses the advisor's question (or appropriately declines and redirects when out-of-scope).
   - 2: Addresses the question partially or with unnecessary verbosity.
   - 1: Off-topic or fails to address the user's request.

CRITICAL SCORING RULES (FOLLOW STRICTLY):
- SCALE DIRECTION: 3 is ALWAYS the highest/passing score; 1 is ALWAYS the lowest/failing score.
- OUT-OF-SCOPE QUERIES: When the Ground Truth states the query is out-of-scope and the Generated Answer politely declines to answer while inviting a Wel Com Wealth Management question without guessing facts, score factual_correctness = 3, faithfulness = 3, and answer_relevance = 3 (verdict: PASS).
- EQUIVALENT NUMBER FORMATS: Indian numbering (e.g., INR 50,00,000 = 50 lakh) and international numbering (e.g., INR 5,000,000 = 5 million) are mathematically identical—treat them as completely equivalent.
- VERIFY BEFORE PENALIZING OMISSIONS: Re-read the entire Generated Answer carefully before claiming a fact or clause was omitted; if the Generated Answer states or quotes the required condition, do not penalize it.
- VERDICT RULE: Set verdict to "PASS" ONLY if factual_correctness == 3 AND faithfulness == 3 AND answer_relevance >= 2; otherwise "FAIL".
ADDITIONAL SUPPORTED DETAILS ARE ALLOWED:
- The Ground Truth Reference is a concise summary of the required core answer. If the Generated Answer includes extra facts, conditions, disclaimers, or citations that are supported by the Retrieved Context and do not contradict the Ground Truth, do not penalize factual_correctness, answer_relevance or faithfulness.

Return ONLY valid JSON: {
  "reason": "<Step-by-step comparison of Ground Truth facts vs. Generated Answer>",
  "factual_correctness": 3,
  "faithfulness": 3,
  "answer_relevance": 3,
  "verdict": "PASS"
}
""".strip()


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return {
            "factual_correctness": 1,
            "faithfulness": 1,
            "answer_relevance": 1,
            "verdict": "FAIL",
            "reason": f"Unparseable judge output: {cleaned[:160]}",
        }
    try:
        parsed = JudgeVerdict.model_validate_json(match.group(0))
        verdict = (
            "PASS"
            if (parsed.factual_correctness >= 3 and parsed.faithfulness >= 2 and parsed.answer_relevance >= 2)
            else "FAIL"
        )
        return {
            "factual_correctness": parsed.factual_correctness,
            "faithfulness": parsed.faithfulness,
            "answer_relevance": parsed.answer_relevance,
            "verdict": verdict,
            "reason": parsed.reason.strip(),
        }
    except Exception as exc:
        return {
            "factual_correctness": None,
            "faithfulness": None,
            "answer_relevance": None,
            "verdict": "FAIL",
            "reason": f"JSON parse error: {exc}",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: LLM-as-a-Judge Evaluation")
    parser.add_argument("--version", required=True, choices=["v1", "v2","v3","v4"], help="Version predictions to judge")
    parser.add_argument(
        "--judge-model",
        default="qwen3.5:2b",
        help="Ollama model name to act as Judge (e.g. qwen3.5:2b)",
    )
    args = parser.parse_args()

    version_tag = args.version.lower()
    pred_file = RESULTS_DIR / f"{version_tag}_with_new model.json"
    if not pred_file.exists():
        raise FileNotFoundError(
            f"Predictions file not found at {pred_file}. Run `python -m evaluation.run_generation --version {version_tag}` first."
        )

    with pred_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    ret_summary = payload["retrieval_summary"]
    predictions: list[dict[str, Any]] = payload["predictions"]

    print(f"Loading Judge model '{args.judge_model}' in Ollama to evaluate {version_tag.upper()} ({len(predictions)} cases)...\n")

    judged_cases: list[dict[str, Any]] = []
    for item in predictions:
        tc_id = item["id"]
        context_snippets = "\n---\n".join(
            f"[{c['document_id']}] {c['text']}" for c in item["retrieved_chunks"]
        )
        if not context_snippets:
            context_snippets = "(No context used / out-of-scope)"

        judge_prompt = (
            f"ADVISOR QUESTION:\n{item['question']}\n\n"
            f"GROUND TRUTH REFERENCE:\n{item['ground_truth']}\n\n"
            f"RETRIEVED CONTEXT:\n{context_snippets}\n\n"
            f"GENERATED ANSWER ({version_tag.upper()}):\n{item['generated_answer']}\n\n"
            "Evaluate the Generated Answer strictly according to the rubric and output JSON."
        )

        t0 = time.perf_counter()
        resp = chat(
            model=args.judge_model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": judge_prompt},
            ],
            think=False,
            format=JudgeVerdict.model_json_schema(),
            options={
                "temperature": 0.0,
                "num_predict": 2048,
                "num_ctx": 8192
            },
        )
        judge_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        scores = parse_judge_json(resp.message.content)

        print(
            f"[{scores['verdict']}] {tc_id} ({item['difficulty']}) | "
            f"Correctness={scores['factual_correctness']}/3 | "
            f"Faithfulness={scores['faithfulness']}/3 | "
            f"Relevance={scores['answer_relevance']}/3 | "
            f"{scores['reason']}"
        )

        judged_cases.append(
            {
                "id": tc_id,
                "difficulty": item["difficulty"],
                "category": item["category"],
                "question": item["question"],
                "expected_doc_ids": item["expected_doc_ids"],
                "retrieved_doc_ids": item["retrieved_doc_ids"],
                "retrieval_metrics": item["retrieval_metrics"],
                "ground_truth": item["ground_truth"],
                "generated_answer": item["generated_answer"],
                "judge_scores": scores,
                "judge_latency_ms": judge_ms,
                "generation_latency_ms": item["latency_ms"],
            }
        )

    total = len(judged_cases)
    passed = sum(1 for c in judged_cases if c["judge_scores"]["verdict"] == "PASS")
    avg_fc = round(sum(c["judge_scores"]["factual_correctness"] for c in judged_cases) / total, 2)
    avg_faith = round(sum(c["judge_scores"]["faithfulness"] for c in judged_cases) / total, 2)
    avg_rel = round(sum(c["judge_scores"]["answer_relevance"] for c in judged_cases) / total, 2)

    by_diff: dict[str, dict[str, Any]] = {}
    grouped = defaultdict(list)
    for c in judged_cases:
        grouped[c["difficulty"]].append(c)

    for diff, items in grouped.items():
        d_ret = [i["retrieval_metrics"] for i in items if i["retrieval_metrics"]["recall_at_k"] is not None]
        by_diff[diff] = {
            "count": len(items),
            "passed": sum(1 for i in items if i["judge_scores"]["verdict"] == "PASS"),
            "pass_rate": round(sum(1 for i in items if i["judge_scores"]["verdict"] == "PASS") / len(items), 4),
            "avg_recall_at_k": round(sum(m["recall_at_k"] for m in d_ret) / len(d_ret), 4) if d_ret else None,
            "avg_mrr": round(sum(m["mrr"] for m in d_ret) / len(d_ret), 4) if d_ret else None,
        }

    final_summary = {
        "version": version_tag.upper(),
        "judge_model": args.judge_model,
        "retrieval": ret_summary,
        "generation": {
            "total_cases": total,
            "passed": passed,
            "pass_rate": round(passed / total, 4),
            "avg_factual_correctness_3": avg_fc,
            "avg_faithfulness_3": avg_faith,
            "avg_answer_relevance_3": avg_rel,
        },
        "by_difficulty": by_diff,
    }

    report_file = RESULTS_DIR / f"{version_tag}_judged_report_with new model_flash_kv.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump({"summary": final_summary, "cases": judged_cases}, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"{version_tag.upper()} LLM-AS-A-JUDGE REPORT COMPLETE (Judge: {args.judge_model})")
    print("=" * 60)
    print(f"Retrieval Hit Rate@{ret_summary['top_k']} : {ret_summary['avg_hit_rate_at_k']*100:.1f}%")
    print(f"Retrieval Recall@{ret_summary['top_k']}   : {ret_summary['avg_recall_at_k']*100:.1f}%")
    print(f"Retrieval MRR        : {ret_summary['avg_mrr']:.4f}")
    print(f"Judge Pass Rate      : {passed}/{total} ({(passed/total)*100:.1f}%)")
    print(f"Factual Correctness  : {avg_fc} / 3.00")
    print(f"Faithfulness         : {avg_faith} / 3.00")
    print(f"Answer Relevance     : {avg_rel} / 3.00")
    print(f"Saved Report         : {report_file}")


if __name__ == "__main__":
    main()