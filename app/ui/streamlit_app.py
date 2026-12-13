import json
import uuid
from typing import Generator

import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"
STREAM_ENDPOINT = f"{API_BASE_URL}/api/v1/chat/stream"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"
EXTRACT_ENDPOINT = f"{API_BASE_URL}/api/v1/client-context/extract"

st.set_page_config(
    page_title="WealthMind — Advisory Decision Support",
    page_icon="💼",
    layout="wide",
)


def _new_chat_session(title: str = "New Client Chat") -> dict:
    return {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "messages": [],
        "client_context": None,
        "client_filename": None,
    }


def _init_sessions() -> None:
    if "chats" not in st.session_state or not st.session_state["chats"]:
        first = _new_chat_session()
        st.session_state["chats"] = {first["id"]: first}
        st.session_state["active_chat_id"] = first["id"]
    elif st.session_state.get("active_chat_id") not in st.session_state["chats"]:
        st.session_state["active_chat_id"] = next(iter(st.session_state["chats"]))


def _derive_chat_title(chat_obj: dict) -> str:
    if chat_obj.get("client_filename"):
        return f"📄 {chat_obj['client_filename']}"
    for m in chat_obj.get("messages", []):
        if m.get("role") == "user" and m.get("content"):
            words = m["content"].strip().split()
            snippet = " ".join(words[:5])
            return snippet + ("..." if len(words) > 5 else "")
    return "New Client Chat"


_init_sessions()
active_chat: dict = st.session_state["chats"][st.session_state["active_chat_id"]]

# Sidebar: New Chat, Chat Sessions, Backend Health & Sample Prompts
with st.sidebar:
    if st.button("➕ New Chat", type="primary", use_container_width=True):
        new_chat = _new_chat_session()
        st.session_state["chats"][new_chat["id"]] = new_chat
        st.session_state["active_chat_id"] = new_chat["id"]
        st.rerun()

    st.subheader("Chat Sessions")
    chat_ids = list(reversed(list(st.session_state["chats"].keys())))
    for cid in chat_ids:
        c_obj = st.session_state["chats"][cid]
        is_active = cid == active_chat["id"]
        label = _derive_chat_title(c_obj)
        col_sel, col_del = st.columns([0.82, 0.18])
        with col_sel:
            if st.button(
                label,
                key=f"select_chat_{cid}",
                type="secondary" if not is_active else "primary",
                use_container_width=True,
            ):
                st.session_state["active_chat_id"] = cid
                st.rerun()
        with col_del:
            if len(st.session_state["chats"]) > 1:
                if st.button("✕", key=f"del_chat_{cid}", help="Close chat"):
                    del st.session_state["chats"][cid]
                    if is_active:
                        st.session_state["active_chat_id"] = next(
                            reversed(list(st.session_state["chats"].keys()))
                        )
                    st.rerun()

    st.divider()
    st.subheader("System Status")
    try:
        health_resp = requests.get(HEALTH_ENDPOINT, timeout=3)
        if health_resp.ok:
            h = health_resp.json()
            st.success(f"Backend: {h.get('status', 'ok').upper()}")
            st.caption(f"Model: `{h.get('model', 'N/A')}` • Top-K: `{h.get('top_k', 'N/A')}`")
        else:
            st.warning("Backend reachable, health degraded.")
    except Exception:
        st.error("FastAPI backend offline (start Uvicorn on :8000).")

    st.divider()
    st.subheader("Quick Prompts")
    sample_queries = [
        "Check client eligibility & suitability for Product Alpha.",
        "Should this application be paused or escalated?",
        "Can I override my client risk profile based on my own judgement?",
    ]
    for idx, q in enumerate(sample_queries):
        if st.button(q, key=f"sample_q_{idx}", use_container_width=True):
            st.session_state["pending_prompt"] = q

# Main header
st.title("WealthMind — Advisory Decision Support")
st.caption(
    "Wel Com Wealth Management • Session-isolated client suitability & policy assistant. "
    "Start a New Chat in the sidebar before evaluating a different client."
)

# Active client banner for this chat session
if active_chat.get("client_context"):
    col_info, col_clear = st.columns([0.86, 0.14])
    with col_info:
        st.info(f"Active Client File in This Chat: **{active_chat['client_filename']}**")
    with col_clear:
        if st.button("Remove File", key=f"clear_client_{active_chat['id']}", use_container_width=True):
            active_chat["client_context"] = None
            active_chat["client_filename"] = None
            st.rerun()


def stream_from_fastapi(
    question: str,
    history: list[dict],
    previous_doc_ids: list[str],
    client_context: str | None,
    client_filename: str | None,
    meta_box: dict,
) -> Generator[str, None, None]:
    recent_history = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-6:]
    ]
    with requests.post(
        STREAM_ENDPOINT,
        json={
            "question": question,
            "history": recent_history,
            "previous_doc_ids": previous_doc_ids,
            "client_context": client_context,
            "client_filename": client_filename,
        },
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data: "):
                continue
            payload = json.loads(raw_line[len("data: ") :])
            event_type = payload.get("type")

            if event_type == "sources":
                meta_box["sources"] = payload.get("sources", [])
                meta_box["retrieval_ms"] = payload.get("retrieval_ms")
            elif event_type == "token":
                token = payload.get("content", "")
                if token:
                    yield token
            elif event_type == "done":
                meta_box["done"] = payload


# Render active chat history
for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("sources"):
                with st.expander(f"Retrieved Sources ({len(msg['sources'])})"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        pages = src.get("page_numbers")
                        page_str = f"pp. {', '.join(map(str, pages))}" if pages else "N/A"
                        bm25 = src.get("bm25_score")
                        bm25_str = f" | BM25: {bm25}" if bm25 is not None else ""
                        st.markdown(
                            f"**{idx}. `{src.get('document_id')}`** — {src.get('document_name')} "
                            f"({page_str}{bm25_str})"
                        )
            if msg.get("telemetry"):
                t = msg["telemetry"]
                usage = t.get("token_usage", {})
                st.caption(
                    f"Retrieval: {t.get('retrieval_ms', 0)} ms • "
                    f"LLM: {t.get('llm_ms', 0)} ms • "
                    f"Tokens: {usage.get('prompt_tokens', 0)} in / "
                    f"{usage.get('completion_tokens', 0)} out "
                    f"({usage.get('total_tokens', 0)} total) • "
                    f"Stop: `{t.get('done_reason')}`"
                )

# Accept either chat input (with optional PDF attachment) or sidebar sample click
submitted = st.chat_input(
    "Ask a policy, suitability, or product question (attach client PDF if needed)...",
    accept_file=True,
    file_type=["pdf"],
)

prompt: str | None = None
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")
elif submitted is not None:
    prompt = (submitted.text or "").strip() or None
    if submitted.files:
        uploaded_file = submitted.files[0]
        try:
            resp = requests.post(
                EXTRACT_ENDPOINT,
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/pdf",
                    )
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            active_chat["client_context"] = data["client_context"]
            active_chat["client_filename"] = data["filename"]
            if not prompt:
                prompt = (
                    f"Summarize {data['filename']} and check eligibility and suitability "
                    f"against Wel Com products and policies."
                )
        except Exception as exc:
            st.error(f"Client file extraction failed: {exc}")
            prompt = None

if prompt:
    prior_history = list(active_chat["messages"])
    last_doc_ids = next(
        (
            m.get("doc_ids", [])
            for m in reversed(prior_history)
            if m.get("role") == "assistant" and m.get("doc_ids")
        ),
        [],
    )
    active_chat["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources_placeholder = st.empty()
        answer_placeholder = st.empty()
        telemetry_placeholder = st.empty()

        meta_box: dict = {"sources": [], "done": {}}
        accumulated_text = ""

        try:
            for token in stream_from_fastapi(
                prompt,
                prior_history,
                last_doc_ids,
                active_chat.get("client_context"),
                active_chat.get("client_filename"),
                meta_box,
            ):
                accumulated_text += token
                answer_placeholder.markdown(accumulated_text + "▌")

            answer_placeholder.markdown(accumulated_text)

            if meta_box.get("sources"):
                with sources_placeholder.container():
                    with st.expander(f"Retrieved Sources ({len(meta_box['sources'])})"):
                        for idx, src in enumerate(meta_box["sources"], start=1):
                            pages = src.get("page_numbers")
                            page_str = f"pp. {', '.join(map(str, pages))}" if pages else "N/A"
                            bm25 = src.get("bm25_score")
                            bm25_str = f" | BM25: {bm25}" if bm25 is not None else ""
                            st.markdown(
                                f"**{idx}. `{src.get('document_id')}`** — {src.get('document_name')} "
                                f"({page_str}{bm25_str})"
                            )

            done_info = meta_box.get("done", {})
            usage = done_info.get("token_usage", {})
            telemetry_placeholder.caption(
                f"Retrieval: {done_info.get('retrieval_ms', meta_box.get('retrieval_ms', 0))} ms • "
                f"LLM: {done_info.get('llm_ms', 0)} ms • "
                f"Tokens: {usage.get('prompt_tokens', 0)} in / "
                f"{usage.get('completion_tokens', 0)} out "
                f"({usage.get('total_tokens', 0)} total) • "
                f"Stop: `{done_info.get('done_reason')}`"
            )

            active_chat["messages"].append(
                {
                    "role": "assistant",
                    "content": accumulated_text,
                    "sources": meta_box.get("sources", []),
                    "doc_ids": [
                        s.get("document_id")
                        for s in meta_box.get("sources", [])
                        if s.get("document_id")
                    ],
                    "telemetry": done_info,
                }
            )
            st.rerun()
        except Exception as exc:
            answer_placeholder.error(f"Streaming error: {exc}")