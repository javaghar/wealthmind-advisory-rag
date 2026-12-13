import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunks.jsonl"

SAMPLE_DOCS = [
    "WM-PROD-002",  # Product Alpha Terms & Conditions
    "WM-PROD-005",  # Product Beta Terms & Conditions
    "WM-PROD-009",  # Product Gamma Eligibility (known cross-page sentence + ■ glyph)
    "WM-POL-002",   # Investment Suitability Policy
    "WM-ADV-001",   # Relationship Manager Operating Manual
    "WM-OPS-003",   # Withdrawal Request Processing Procedure
]


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS_FILE.open("r", encoding="utf-8") if line.strip()]

    print(f"Total chunks loaded: {len(chunks)}\n")

    print("=== SHORT CHUNKS (< 100 TOKENS) ===")
    for c in chunks:
        if c["token_count"] < 100:
            print(f"[{c['chunk_id']}] pages={c['page_numbers']} tokens={c['token_count']}")
            print(f"TEXT: {repr(c['text'])}\n")

    print("=== REPRESENTATIVE SAMPLES ACROSS CATEGORIES ===")
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["document_id"], []).append(c)

    for doc_id in SAMPLE_DOCS:
        doc_chunks = by_doc.get(doc_id, [])
        print("-" * 70)
        print(f"DOCUMENT: {doc_id} (Total chunks: {len(doc_chunks)})")
        for c in doc_chunks:
            print(
                f"\n  -> {c['chunk_id']} | pages={c['page_numbers']} | "
                f"tokens={c['token_count']} | status={c['status']}"
            )
            print("  " + c["text"].replace("\n", "\n  "))


if __name__ == "__main__":
    main()