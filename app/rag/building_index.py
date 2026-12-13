import json
import shutil
import time
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = PROJECT_ROOT / "datasets" / "processed" / "chunks.jsonl"
CHROMA_DIR = PROJECT_ROOT / "datasets" / "chroma_db"
COLLECTION_NAME = "wealthmind_v1"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def sanitize_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """
    ChromaDB metadata values must be str, int, float, or bool (no None or lists).
    """
    page_nums = chunk.get("page_numbers") or []
    return {
        "document_id": str(chunk["document_id"]),
        "document_name": str(chunk["document_name"]),
        "document_type": str(chunk["document_type"]),
        "category": str(chunk["category"]),
        "product": str(chunk.get("product") or "general"),
        "department": str(chunk.get("department") or ""),
        "owner": str(chunk.get("owner") or ""),
        "version": str(chunk.get("version") or ""),
        "status": str(chunk.get("status") or ""),
        "confidentiality": str(chunk.get("confidentiality") or ""),
        "source_file": str(chunk["source_file"]),
        "page_start": int(chunk["page_start"]),
        "page_end": int(chunk["page_end"]),
        "page_numbers": ",".join(str(p) for p in page_nums),
        "chunk_index": int(chunk["chunk_index"]),
        "token_count": int(chunk["token_count"]),
    }


def build_v1_index(reset: bool = True) -> None:
    chunks = load_chunks(CHUNKS_FILE)
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE}")

    print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}' on CPU...")
    t0 = time.perf_counter()
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    load_time = time.perf_counter() - t0
    print(f"Embedding model loaded on CPU in {load_time:.2f}s")

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [sanitize_metadata(c) for c in chunks]

    print("Generating normalized 384-d embeddings on CPU...")
    t1 = time.perf_counter()
    embeddings = embedder.encode(
        documents,
        batch_size=16,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).tolist()
    embed_time = time.perf_counter() - t1
    print(f"Generated {len(embeddings)} embeddings (dim={len(embeddings[0])}) in {embed_time:.2f}s")

    if reset and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    # Re-open client to verify persistence on disk
    verify_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    verify_collection = verify_client.get_collection(name=COLLECTION_NAME)
    stored_count = verify_collection.count()

    print("\nWEALTHMIND V1 CHROMADB INDEX REPORT")
    print("=" * 45)
    print(f"Persist directory   : {CHROMA_DIR}")
    print(f"Collection name     : {COLLECTION_NAME}")
    print(f"Stored chunks       : {stored_count}")
    print(f"Embedding dimension : {len(embeddings[0])}")

    # Smoke test 1: Unfiltered semantic query
    test_query = "What are the premature withdrawal charges and minimum holding period for Product Alpha?"
    query_vec = embedder.encode([test_query], normalize_embeddings=True).tolist()
    results = verify_collection.query(query_embeddings=query_vec, n_results=3)

    print(f"\nSmoke Test 1 (Top-3 semantic search): '{test_query}'")
    for rank, (cid, meta, dist) in enumerate(
        zip(results["ids"][0], results["metadatas"][0], results["distances"][0]),
        start=1,
    ):
        sim_score = 1.0 - float(dist)
        print(
            f"  #{rank} {cid} | doc={meta['document_id']} ({meta['document_name']}) "
            f"| pages={meta['page_numbers']} | cosine_sim={sim_score:.4f}"
        )

    # Smoke test 2: Metadata-filtered query (Product Beta)
    filter_query = "What are the withdrawal terms and notice period?"
    filter_vec = embedder.encode([filter_query], normalize_embeddings=True).tolist()
    filtered = verify_collection.query(
        query_embeddings=filter_vec,
        n_results=2,
        where={"product": "Product Beta"},
    )

    print(f"\nSmoke Test 2 (Metadata filter where product='Product Beta'): '{filter_query}'")
    for rank, (cid, meta, dist) in enumerate(
        zip(filtered["ids"][0], filtered["metadatas"][0], filtered["distances"][0]),
        start=1,
    ):
        sim_score = 1.0 - float(dist)
        print(
            f"  #{rank} {cid} | doc={meta['document_id']} ({meta['document_name']}) "
            f"| pages={meta['page_numbers']} | cosine_sim={sim_score:.4f}"
        )


if __name__ == "__main__":
    build_v1_index(reset=True)