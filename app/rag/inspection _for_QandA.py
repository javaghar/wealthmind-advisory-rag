import json
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunks.jsonl"


def main() -> None:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_doc[row["document_id"]].append(row)

    for doc_id in sorted(by_doc.keys()):
        chunks = by_doc[doc_id]
        name = chunks[0]["document_name"]
        status = chunks[0]["status"]
        pages = sorted({p for c in chunks for p in c["page_numbers"]})
        full_text = "\n".join(c["text"] for c in chunks)
        lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
        # Print document header + numbered/bulleted headings & key rule lines
        print(f"=== {doc_id} | {name} | status={status} | pages={pages} ===")
        for ln in lines:
            if (
                ln[0].isdigit()
                or "INR" in ln
                or "day" in ln.lower()
                or "month" in ln.lower()
                or "year" in ln.lower()
                or "not specified" in ln.lower()
                or "unknown" in ln.lower()
                or "unspecified" in ln.lower()
                or "authority" in ln.lower()
                or "escalat" in ln.lower()
                or "draft" in ln.lower()
                or "must" in ln.lower()
            ):
                print(f"  {ln[:140]}")
        print()


if __name__ == "__main__":
    main()