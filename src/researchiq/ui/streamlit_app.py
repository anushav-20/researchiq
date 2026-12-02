"""Streamlit front end for ResearchIQ. Talks to the FastAPI service at RIQ_API_URL.

streamlit run src/researchiq/ui/streamlit_app.py
"""

from __future__ import annotations

import os
import uuid

import httpx
import streamlit as st

API = os.environ.get("RIQ_API_URL", "http://localhost:8000").rstrip("/")
HEADERS = {"X-API-Key": os.environ["RIQ_API_KEY"]} if os.environ.get("RIQ_API_KEY") else {}

st.set_page_config(page_title="ResearchIQ", page_icon="🔬", layout="wide")


def call(method: str, path: str, **kwargs):
    try:
        response = httpx.request(method, f"{API}{path}", headers=HEADERS, timeout=180, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(f"API error {exc.response.status_code}: {exc.response.text[:300]}")
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API}: {exc}")
    return None


if "session" not in st.session_state:
    st.session_state.session = uuid.uuid4().hex
    st.session_state.chat = []

st.title("🔬 ResearchIQ")
st.caption(
    "Ask questions across research papers, compare them, find research gaps and summarise. Every answer cites paper, section and page."
)

health = call("GET", "/api/health")
papers = call("GET", "/api/papers") or []
names = {p["doc_id"]: p["title"].split(":")[0] for p in papers}

with st.sidebar:
    st.header("Library")
    if health:
        st.write(f"**{health['papers']}** papers · **{health['chunks']}** chunks")
        st.caption(
            f"embedder `{health['embedder']}` · reranker `{health['reranker']}` · llm `{health['llm']}`"
        )
    uploads = st.file_uploader("Upload research papers (PDF)", type=["pdf"], accept_multiple_files=True)
    if uploads and st.button("Add to library", type="primary"):
        result = call(
            "POST",
            "/api/papers",
            files=[("files", (u.name, u.getvalue(), "application/pdf")) for u in uploads],
        )
        if result:
            for err in result["errors"]:
                st.warning(f"{err['file']}: {err['error']}")
            st.rerun()
    for p in papers:
        cols = st.columns([6, 1])
        cols[0].caption(f"**{names[p['doc_id']]}** · {p['n_pages']} pages")
        if cols[1].button("✕", key=f"del-{p['doc_id']}"):
            call("DELETE", f"/api/papers/{p['doc_id']}")
            st.rerun()
    st.header("Settings")
    scope = st.multiselect("Limit questions to", options=list(names), format_func=lambda i: names[i])
    rerank = st.toggle("Reranking", value=True)
    if st.button("New conversation"):
        call("DELETE", f"/api/sessions/{st.session_state.session}")
        st.session_state.chat = []
        st.rerun()

ask_tab, compare_tab, gaps_tab, summary_tab, search_tab = st.tabs(
    ["💬 Ask", "⚖️ Compare", "🧭 Research gaps", "📝 Summaries", "🔎 Search"]
)

with ask_tab:
    for turn in st.session_state.chat:
        with st.chat_message(turn["role"]):
            st.write(turn["content"])
    question = st.chat_input("Ask about your papers (follow-up questions work: 'what are its limitations?')")
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"), st.spinner("Searching…"):
            res = call(
                "POST",
                "/api/ask",
                json={
                    "question": question,
                    "session_id": st.session_state.session,
                    "paper_ids": scope or None,
                    "rerank": rerank,
                },
            )
            if res:
                st.write(res["answer"])
                for c in res["citations"]:
                    page = f", p. {c['page']}" if c["page"] else ""
                    with st.expander(f"[{c['n']}] {c['doc']} › {c['section']}{page}"):
                        st.write(c["snippet"])
                faith = res.get("faithfulness")
                cols = st.columns(3)
                cols[0].metric("Faithfulness", f"{faith['score']:.0%}" if faith else "n/a")
                cols[1].metric("Latency", f"{res['timings_ms'].get('total', 0):.0f} ms")
                cols[2].metric(
                    "Searched", ", ".join(names.get(i, i) for i in res["scoped_to"]) or "all papers"
                )
                if res["removed_unsupported_claims"]:
                    st.warning(
                        "Removed unsupported statements: " + "; ".join(res["removed_unsupported_claims"])
                    )
                if res["standalone"] != res["question"]:
                    st.caption(f"Understood as: {res['standalone']}")
                st.session_state.chat.append({"role": "assistant", "content": res["answer"]})

with compare_tab:
    picked = st.multiselect(
        "Papers to compare (2 or more)", options=list(names), format_func=lambda i: names[i], key="cmp"
    )
    if st.button("Compare") and len(picked) >= 2:
        out = call("POST", "/api/compare", json={"paper_ids": picked})
        if out:
            st.markdown(out["markdown"])
    elif len(picked) < 2:
        st.info("Select at least two papers.")

with gaps_tab:
    picked = st.multiselect(
        "Papers (empty = whole library)", options=list(names), format_func=lambda i: names[i], key="gaps"
    )
    if st.button("Find research gaps"):
        out = call("POST", "/api/gaps", json={"paper_ids": picked or None})
        if out:
            st.markdown(out["markdown"] or "No limitations or future-work statements found.")
            st.caption(f"method: {out['method']}")

with summary_tab:
    pick = st.selectbox("Paper", options=list(names), format_func=lambda i: names[i]) if names else None
    if pick and st.button("Summarise"):
        out = call("GET", f"/api/papers/{pick}/summary")
        if out:
            st.markdown(out["markdown"])
            st.caption(f"method: {out['method']}")

with search_tab:
    q = st.text_input("Semantic search (finds passages even without the exact words)")
    mode = st.radio("Mode", ["hybrid", "vector", "bm25"], horizontal=True)
    if q:
        for r in call("GET", "/api/search", params={"q": q, "k": 8, "mode": mode}) or []:
            with st.expander(f"{r['score']:.3f} · {r['doc']} › {r['section']} (p. {r['page']})"):
                st.write(r["text"])
