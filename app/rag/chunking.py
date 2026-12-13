import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "datasets" / "processed" / "cleaned_pages.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunks.jsonl"
REPORT_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunking_report.json"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_CHUNK_TOKENS = 480      # Hard cap safely below BGE-small's 512-token limit
TARGET_CHUNK_TOKENS = 440   # Target size (~500 token neighborhood)
OVERLAP_TOKENS = 90         # ~100 token overlap at semantic boundaries


def load_cleaned_pages(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}") from exc
    return records


def count_tokens(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_into_units(text: str) -> list[tuple[str, int, int]]:
    """
    Splits full document text into ordered semantic units (paragraphs first,
    falling back to lines and sentences if a single block exceeds MAX_CHUNK_TOKENS),
    while preserving exact (unit_text, start_char, end_char) offsets in full_text.
    """
    units: list[tuple[str, int, int]] = []
    # Split on double newlines (paragraph/section breaks) while keeping offsets
    para_pattern = re.compile(r"\n\s*\n")
    cursor = 0

    for match in para_pattern.finditer(text):
        para_text = text[cursor : match.start()].strip()
        if para_text:
            actual_start = text.find(para_text, cursor, match.start())
            units.append((para_text, actual_start, actual_start + len(para_text)))
        cursor = match.end()

    tail = text[cursor:].strip()
    if tail:
        actual_start = text.find(tail, cursor)
        units.append((tail, actual_start, actual_start + len(tail)))

    return units


def subdivide_large_unit(
    unit_text: str, unit_start: int, tokenizer, max_tokens: int
) -> list[tuple[str, int, int]]:
    """
    If a single paragraph block exceeds max_tokens, split it by single newlines
    and then by sentence boundaries while keeping exact document character offsets.
    """
    if count_tokens(unit_text, tokenizer) <= max_tokens:
        return [(unit_text, unit_start, unit_start + len(unit_text))]

    # First split by line breaks, then by sentence punctuation followed by space
    sub_spans: list[tuple[str, int, int]] = []
    pieces = re.split(r"(?<=[.!?])\s+|\n+", unit_text)
    search_pos = 0

    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        rel_start = unit_text.find(piece, search_pos)
        if rel_start == -1:
            rel_start = search_pos
        rel_end = rel_start + len(piece)
        search_pos = rel_end

        if count_tokens(piece, tokenizer) <= max_tokens:
            sub_spans.append((piece, unit_start + rel_start, unit_start + rel_end))
        else:
            # Word-level fallback only if a single sentence exceeds max_tokens
            words = piece.split()
            buf: list[str] = []
            buf_start = rel_start
            for word in words:
                candidate = " ".join(buf + [word])
                if buf and count_tokens(candidate, tokenizer) > max_tokens:
                    chunk_str = " ".join(buf)
                    sub_spans.append(
                        (chunk_str, unit_start + buf_start, unit_start + buf_start + len(chunk_str))
                    )
                    buf = [word]
                    next_idx = unit_text.find(word, buf_start + len(chunk_str))
                    buf_start = next_idx if next_idx != -1 else buf_start + len(chunk_str)
                else:
                    buf.append(word)
            if buf:
                chunk_str = " ".join(buf)
                sub_spans.append(
                    (chunk_str, unit_start + buf_start, unit_start + buf_start + len(chunk_str))
                )

    return sub_spans


def resolve_page_numbers(
    start_char: int, end_char: int, page_spans: list[tuple[int, int, int]]
) -> list[int]:
    """Maps a chunk's character span back to all PDF pages it touches."""
    pages = [
        page_num
        for page_num, p_start, p_end in page_spans
        if max(start_char, p_start) < min(end_char, p_end)
    ]
    return sorted(set(pages)) if pages else [page_spans[0][0]]


def chunk_document(doc_pages: list[dict[str, Any]], tokenizer) -> list[dict[str, Any]]:
    doc_pages = sorted(doc_pages, key=lambda p: p["page_number"])
    first_page = doc_pages[0]

    # Stitch pages into a continuous document string while recording page char ranges
    stitched_parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    current_offset = 0

    for idx, page in enumerate(doc_pages):
        page_text = page["text"].strip()
        if idx > 0:
            # Use single space if previous page ended mid-sentence, else paragraph break
            prev_text = stitched_parts[-1]
            separator = " " if prev_text and prev_text[-1] not in ".!?:;" else "\n\n"
            stitched_parts.append(separator)
            current_offset += len(separator)

        start_offset = current_offset
        stitched_parts.append(page_text)
        current_offset += len(page_text)
        page_spans.append((page["page_number"], start_offset, current_offset))

    full_text = "".join(stitched_parts)

    # Extract paragraph units and subdivide any oversized blocks
    raw_units = split_into_units(full_text)
    atomic_units: list[tuple[str, int, int]] = []
    for u_text, u_start, u_end in raw_units:
        atomic_units.extend(
            subdivide_large_unit(u_text, u_start, tokenizer, MAX_CHUNK_TOKENS)
        )

    # Assemble chunks with semantic overlap
    chunks: list[dict[str, Any]] = []
    i = 0
    n = len(atomic_units)

    while i < n:
        selected: list[tuple[str, int, int]] = []
        j = i

        while j < n:
            candidate_units = selected + [atomic_units[j]]
            candidate_text = "\n\n".join(u[0] for u in candidate_units)
            tok_count = count_tokens(candidate_text, tokenizer)

            if selected and tok_count > TARGET_CHUNK_TOKENS:
                break
            selected.append(atomic_units[j])
            j += 1

        chunk_text = "\n\n".join(u[0] for u in selected)
        chunk_start = selected[0][1]
        chunk_end = selected[-1][2]
        pages = resolve_page_numbers(chunk_start, chunk_end, page_spans)
        token_len = count_tokens(chunk_text, tokenizer)

        chunk_index = len(chunks) + 1
        doc_id = first_page["document_id"]
        chunk_id = f"{doc_id}-CH-{chunk_index:03d}"

        chunks.append(
            {
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "document_id": doc_id,
                "document_name": first_page["document_name"],
                "document_type": first_page["document_type"],
                "category": first_page["category"],
                "product": first_page.get("product"),
                "department": first_page.get("department"),
                "owner": first_page.get("owner"),
                "version": first_page.get("version"),
                "status": first_page.get("status"),
                "confidentiality": first_page.get("confidentiality"),
                "source_file": first_page["source_file"],
                "page_numbers": pages,
                "page_start": pages[0],
                "page_end": pages[-1],
                "token_count": token_len,
                "character_count": len(chunk_text),
                "text": chunk_text,
            }
        )

        if j >= n:
            break

        # Walk backward from j-1 to retain ~OVERLAP_TOKENS of trailing units
        overlap_acc = 0
        next_i = j
        for k in range(j - 1, i, -1):
            unit_tokens = count_tokens(atomic_units[k][0], tokenizer)
            if overlap_acc + unit_tokens <= OVERLAP_TOKENS:
                overlap_acc += unit_tokens
                next_i = k
            else:
                break

        i = next_i if next_i > i else j

    return chunks


def main() -> None:
    print(f"Loading tokenizer for {EMBEDDING_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)

    pages = load_cleaned_pages(INPUT_FILE)
    pages_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in pages:
        pages_by_doc[page["document_id"]].append(page)

    all_chunks: list[dict[str, Any]] = []
    chunks_per_doc: dict[str, int] = {}

    for doc_id in sorted(pages_by_doc.keys()):
        doc_chunks = chunk_document(pages_by_doc[doc_id], tokenizer)
        all_chunks.extend(doc_chunks)
        chunks_per_doc[doc_id] = len(doc_chunks)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    token_counts = [c["token_count"] for c in all_chunks]
    cross_page_chunks = sum(1 for c in all_chunks if len(c["page_numbers"]) > 1)

    report = {
        "embedding_model_tokenizer": EMBEDDING_MODEL_NAME,
        "target_chunk_tokens": TARGET_CHUNK_TOKENS,
        "max_chunk_tokens": MAX_CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "documents_processed": len(pages_by_doc),
        "total_chunks": len(all_chunks),
        "cross_page_chunks": cross_page_chunks,
        "min_tokens": min(token_counts) if token_counts else 0,
        "max_tokens": max(token_counts) if token_counts else 0,
        "avg_tokens": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0,
        "chunks_per_document": chunks_per_doc,
    }

    with REPORT_FILE.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nWEALTHMIND CHUNKING REPORT")
    print("=" * 45)
    print(f"Documents processed : {report['documents_processed']}")
    print(f"Total chunks        : {report['total_chunks']}")
    print(f"Cross-page chunks   : {report['cross_page_chunks']}")
    print(f"Min tokens          : {report['min_tokens']}")
    print(f"Max tokens          : {report['max_tokens']}")
    print(f"Avg tokens          : {report['avg_tokens']}")
    print(f"Output saved to     : {OUTPUT_FILE}")
    print(f"Report saved to     : {REPORT_FILE}")


if __name__ == "__main__":
    main()