import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator

import io
from pypdf import PdfReader

import httpx
import ollama
from fastapi import FastAPI, HTTPException, Request, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.rag.v3_pipeline import V3RAGPipeline

settings = get_settings()
gpu_semaphore = asyncio.Semaphore(1)
pipeline: V3RAGPipeline | None = None


def write_audit_log(entry: dict) -> None:
    log_path = Path(settings.AUDIT_LOG_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = V3RAGPipeline()
    # Pre-warm model in VRAM so first advisor request has zero cold-start delay
    try:
        await asyncio.to_thread(
            ollama.chat,
            model=settings.LLM_MODEL_NAME,
            messages=[{"role": "user", "content": "ping"}],
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            options={"num_ctx": settings.NUM_CTX, "num_predict": 1},
        )
    except Exception as exc:
        print(f"[WARN] Ollama warm-up skipped: {exc}")
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=12000)  #4000,12000


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)
    previous_doc_ids: list[str] = Field(default_factory=list)
    client_context: str | None = Field(default=None, max_length=5000)
    client_filename: str | None = Field(default=None, max_length=255)

MAX_CLIENT_TEXT_CHARS = 3800


def _extract_client_text(filename: str, raw_bytes: bytes) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages_text if p)
    elif lower.endswith(".docx"):
        try:
            import docx  # type: ignore
        except ImportError as exc:
            raise HTTPException(
                status_code=400,
                detail="DOCX support requires python-docx. Please upload a .pdf file.",
            ) from exc
        doc = docx.Document(io.BytesIO(raw_bytes))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_txt:
                    parts.append(row_txt)
        text = "\n".join(parts)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload a .pdf file.")

    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not text:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in the uploaded file (scanned image PDFs need OCR).",
        )
    return text[:MAX_CLIENT_TEXT_CHARS]


@app.post("/api/v1/client-context/extract")
async def extract_client_context(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    extracted = _extract_client_text(file.filename or "client_file.pdf", raw_bytes)
    return {
        "filename": file.filename,
        "char_count": len(extracted),
        "client_context": extracted,
    }

@app.get("/health")
async def health_check():
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            ollama_ok = resp.status_code == 200
    except Exception:
        ollama_ok = False

    return {
        "status": "ok" if (pipeline is not None and ollama_ok) else "degraded",
        "pipeline_ready": pipeline is not None,
        "ollama_reachable": ollama_ok,
        "model": settings.LLM_MODEL_NAME,
        "top_k": settings.TOP_K,
    }


@app.post("/api/v1/chat")
async def chat_sync(payload: ChatRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized.")

    question = payload.question.strip()
    async with gpu_semaphore:
        result = await asyncio.to_thread(pipeline.query, question)


    token_usage = result.get("token_usage") or {
        "prompt_tokens": int(result.get("prompt_eval_count") or 0),
        "completion_tokens": int(result.get("eval_count") or 0),
        "total_tokens": int(result.get("prompt_eval_count") or 0)
        + int(result.get("eval_count") or 0),
    }
    write_audit_log(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "retrieved_doc_ids": [c["document_id"] for c in result.get("chunks", [])],
            "abstained": len(result.get("chunks", [])) == 0,
            "done_reason": result.get("stop_reason") or result.get("done_reason"),
            "answer": result["answer"],
            "latency_ms": result.get("latency_ms", {}),
            "token_usage": token_usage,
        }
    )
    return result


@app.post("/api/v1/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized.")

    question = payload.question.strip()
    history_dicts = [t.model_dump() for t in payload.history[-6:]]

    async def event_generator() -> AsyncGenerator[str, None]:
        collected_tokens: list[str] = []
        sources_meta: list[dict] = []
        resolved_query: str = question
        done_meta: dict = {}

        async with gpu_semaphore:
            iterator = iter(pipeline.stream_query(question,history=history_dicts,previous_doc_ids=payload.previous_doc_ids[-8:], client_context=payload.client_context,
                    client_filename=payload.client_filename))
            while True:
                if await request.is_disconnected():
                    break
                event = await asyncio.to_thread(next, iterator, None)
                if event is None:
                    break

                if event["type"] == "sources":
                    sources_meta = event["sources"]
                    resolved_query = event.get("resolved_query", question)
                elif event["type"] == "token":
                    collected_tokens.append(event["content"])
                elif event["type"] == "done":
                    done_meta = event

                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        if collected_tokens or done_meta.get("abstained"):
            write_audit_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "question": question,
                    "resolved_query": resolved_query,
                    "retrieved_doc_ids": [s["document_id"] for s in sources_meta],
                    "abstained": done_meta.get("abstained", False),
                    "done_reason": done_meta.get("done_reason"),
                    "answer": "".join(collected_tokens),
                    "retrieval_ms": done_meta.get("retrieval_ms"),
                    "llm_ms": done_meta.get("llm_ms"),
                    "token_usage": done_meta.get(
                        "token_usage",
                        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    ),
                }
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )