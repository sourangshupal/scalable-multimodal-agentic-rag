from __future__ import annotations

import os
import time
import uuid
from typing import Any

import httpx
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
DEFAULT_TOKEN = os.getenv("DEMO_TOKEN", "demo-token-local-dev")
SAMPLE_QUESTIONS = [
    "What is the notice period in the current synthetic policy?",
    "What is the difference in revenue between fiscal year 2023 and fiscal year 2024?",
    "According to the chart, how many active users were there in Q4 2024?",
    "What is the boiling point of tungsten on Mars?",
]

st.set_page_config(page_title="Scalable Multimodal Agentic RAG", layout="wide")
st.title("Scalable Multimodal Agentic RAG")


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {st.session_state.get('token', DEFAULT_TOKEN)}"}


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
        err = body.get("error", {})
        return f"{err.get('code', response.status_code)}: {err.get('message', response.text[:200])}"
    except Exception:
        return f"HTTP {response.status_code}: {response.text[:200]}"


def _offline(exc: Exception) -> httpx.Response:
    return httpx.Response(
        503,
        json={"error": {"code": "API_UNAVAILABLE", "message": f"Cannot reach API at {API_BASE}: {type(exc).__name__}"}},
    )


def _api_get(path: str, **kwargs: Any) -> httpx.Response:
    try:
        return httpx.get(f"{API_BASE}{path}", headers=_headers(), timeout=kwargs.pop("timeout", 30), **kwargs)
    except httpx.HTTPError as exc:
        return _offline(exc)


def _api_post(path: str, **kwargs: Any) -> httpx.Response:
    try:
        return httpx.post(
            f"{API_BASE}{path}",
            headers={**_headers(), **kwargs.pop("headers", {})},
            timeout=kwargs.pop("timeout", 90),
            **kwargs,
        )
    except httpx.HTTPError as exc:
        return _offline(exc)


def _api_delete(path: str) -> httpx.Response:
    try:
        return httpx.delete(f"{API_BASE}{path}", headers=_headers(), timeout=30)
    except httpx.HTTPError as exc:
        return _offline(exc)


def _documents() -> list[dict[str, Any]]:
    response = _api_get("/api/v1/documents", params={"limit": 100})
    if response.status_code != 200:
        st.error(_error_text(response))
        return []
    return response.json().get("items", [])


def _doc_label(doc: dict[str, Any]) -> str:
    return f"{doc['title']}  ·  {doc['document_id'][:8]}  ·  {doc['lifecycle']}"


with st.sidebar:
    st.header("Connection")
    st.session_state.setdefault("token", DEFAULT_TOKEN)
    st.session_state["token"] = st.text_input("Bearer token (demo)", value=st.session_state["token"], type="password")
    st.caption(f"API: {API_BASE}")
    ready = _api_get("/health/ready")
    st.status("API ready" if ready.status_code == 200 else f"API not ready ({ready.status_code})", state="complete" if ready.status_code == 200 else "error")
    caps = _api_get("/api/v1/capabilities")
    if caps.status_code == 200:
        cap = caps.json()
        st.write("Backends:")
        st.json({"llm": cap.get("llm"), "vlm": cap.get("vlm"), "visual": cap.get("visual"), "graph": cap.get("graph")}, expanded=False)

tab_kb, tab_inspect, tab_ask, tab_eval = st.tabs(["Knowledge base", "Document inspection", "Ask", "Evaluation"])

with tab_kb:
    st.subheader("Upload a document")
    with st.form("upload_form", clear_on_submit=False):
        uploaded = st.file_uploader("PDF, DOCX, PPTX or HTML", type=["pdf", "docx", "pptx", "html", "htm"])
        col1, col2 = st.columns(2)
        title = col1.text_input("Title")
        source_key = col2.text_input("Source key (stable logical source)")
        submitted = st.form_submit_button("Upload")
    if submitted:
        if uploaded is None:
            st.warning("Choose a file first")
        else:
            idem = st.session_state.setdefault("upload_idem", str(uuid.uuid4()))
            data = {"title": title or (uploaded.name if uploaded else "Untitled"), "source_key": source_key or str(uuid.uuid4())}
            response = _api_post(
                "/api/v1/documents",
                headers={"Idempotency-Key": idem},
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")},
                data=data,
            )
            if response.status_code in (200, 202):
                body = response.json()
                st.success(f"status={response.status_code} exact_reuse={body.get('exact_reuse')} job={body.get('job_id')}")
                st.session_state["last_job_id"] = body.get("job_id")
                st.session_state["last_document_id"] = body.get("document_id")
                st.session_state.pop("upload_idem", None)
            else:
                st.error(_error_text(response))

    if st.session_state.get("last_job_id"):
        job_id = st.session_state["last_job_id"]
        job = _api_get(f"/api/v1/jobs/{job_id}")
        if job.status_code == 200:
            jb = job.json()
            st.info(f"Job {job_id[:8]} · state={jb['state']} · stage={jb['stage']} · attempts={jb['attempts']} · error={jb['error_code']}")
            if jb["state"] in ("QUEUED", "RUNNING", "RETRYING"):
                if st.button("Refresh job status"):
                    st.rerun()
            elif jb["state"] == "FAILED":
                if st.button("Retry failed job"):
                    retried = _api_post(f"/api/v1/jobs/{job_id}/retry")
                    st.success("Retry enqueued") if retried.status_code == 202 else st.error(_error_text(retried))

    st.subheader("Documents")
    docs = _documents()
    if not docs:
        st.caption("No documents yet. Upload one above or run `make seed`.")
    else:
        st.dataframe(
            [{"document_id": d["document_id"], "title": d["title"], "source_key": d["source_key"], "lifecycle": d["lifecycle"], "active_version": d["active_version_id"], "status": d.get("active_version_status")} for d in docs],
            use_container_width=True,
            hide_index=True,
        )
        doc = st.selectbox("Inspect document", docs, format_func=_doc_label)
        if doc:
            detail = _api_get(f"/api/v1/documents/{doc['document_id']}")
            if detail.status_code == 200:
                versions = detail.json()["versions"]
                st.dataframe(
                    [{"version_id": v["version_id"], "version_no": v["version_no"], "status": v["status"], "text_points": v["expected_text_points"], "visual_status": v["visual_status"], "failure_code": v["failure_code"], "activated_at": v["activated_at"]} for v in versions],
                    use_container_width=True,
                    hide_index=True,
                )
                if len(versions) >= 2:
                    labels = {f"v{v['version_no']} ({v['status']})": v["version_id"] for v in versions}
                    col_a, col_b = st.columns(2)
                    new_label = col_a.selectbox("New version", list(labels), index=list(labels).index(list(labels)[-1]))
                    old_label = col_b.selectbox("Compare against", list(labels), index=0)
                    if st.button("Show version diff"):
                        diff = _api_get(
                            f"/api/v1/documents/{doc['document_id']}/versions/{labels[new_label]}/diff",
                            params={"against": labels[old_label]},
                        )
                        if diff.status_code == 200:
                            st.json(diff.json()["counts"])
                            st.write("Added chunks:", [c["text_hint"] if "text_hint" in c else c["content_hash"][:10] for c in diff.json()["added_chunks"]])
                        else:
                            st.error(_error_text(diff))
                    if st.button("Show duplicate candidates for latest version"):
                        dups = _api_get(f"/api/v1/documents/{doc['document_id']}/versions/{labels[new_label]}/duplicates")
                        if dups.status_code == 200:
                            st.json(dups.json().get("candidates", []))
                        else:
                            st.error(_error_text(dups))
                jobs_response = _api_get(f"/api/v1/documents/{doc['document_id']}/jobs")
                if jobs_response.status_code == 200:
                    st.caption("Jobs")
                    st.dataframe(jobs_response.json().get("jobs", []), use_container_width=True, hide_index=True)
                if st.button("Delete document (revoke immediately)", type="secondary"):
                    deleted = _api_delete(f"/api/v1/documents/{doc['document_id']}")
                    st.success("Delete queued") if deleted.status_code == 202 else st.error(_error_text(deleted))

with tab_inspect:
    st.subheader("Structured document inspection")
    docs = _documents()
    if not docs:
        st.caption("No documents available.")
    else:
        doc = st.selectbox("Document", docs, format_func=_doc_label, key="inspect_doc")
        detail = _api_get(f"/api/v1/documents/{doc['document_id']}")
        if detail.status_code == 200 and detail.json().get("versions"):
            versions = detail.json()["versions"]
            version = st.selectbox(
                "Version",
                versions,
                format_func=lambda v: f"v{v['version_no']} · {v['status']}",
                key="inspect_version",
            )
            chunks_response = _api_get(f"/api/v1/documents/{doc['document_id']}/versions/{version['version_id']}/chunks")
            if chunks_response.status_code == 200:
                chunks = chunks_response.json().get("chunks", [])
                st.caption(f"{len(chunks)} chunks; headings/sections, text, table grids and page images from immutable artifacts.")
                for chunk in chunks:
                    with st.expander(f"#{chunk['ordinal']} · {chunk['modality']} · {' > '.join(chunk['section_path'] or []) or '—'} · pages {chunk['page_start']}–{chunk['page_end']}"):
                        st.text(chunk["text"])
                        prov = chunk.get("provenance") or {}
                        if prov.get("bboxes"):
                            st.caption(f"bboxes: {len(prov['bboxes'])} source positions")
                        if chunk.get("artifact_key"):
                            art = _api_get(f"/api/v1/documents/{doc['document_id']}/versions/{version['version_id']}/chunks/{chunk['chunk_id']}/artifact")
                            if art.status_code == 200:
                                if art.headers.get("content-type", "").startswith("image/"):
                                    st.image(art.content)
                                else:
                                    st.json(art.json())
            page_no = st.number_input("Page image number", min_value=1, step=1, value=1)
            page = _api_get(f"/api/v1/documents/{doc['document_id']}/versions/{version['version_id']}/pages/{int(page_no)}/image")
            if page.status_code == 200:
                st.image(page.content, caption=f"Original page {int(page_no)}")
            else:
                st.caption("No rendered page image for this page/version (e.g., HTML/DOCX or not rendered).")

with tab_ask:
    st.subheader("Ask the knowledge base")
    docs = _documents()
    doc_options = {f"{d['title']} ({d['document_id'][:8]})": d["document_id"] for d in docs}
    col1, col2, col3 = st.columns([1, 2, 1])
    mode = col1.selectbox("Mode", ["adaptive", "baseline", "advanced", "agentic"], index=0)
    include_trace = col3.checkbox("Include sanitized trace", value=True)
    question = st.selectbox("Sample question", SAMPLE_QUESTIONS) if not st.session_state.get("custom_q") else ""
    question_input = st.text_area("Question", value=question or st.session_state.get("question", SAMPLE_QUESTIONS[0]))
    selected_docs = st.multiselect("Restrict to documents (optional; default all authorized)", list(doc_options.keys()))
    if st.button("Ask", type="primary"):
        payload = {
            "question": question_input,
            "mode": mode,
            "document_ids": [doc_options[label] for label in selected_docs],
            "include_trace": include_trace,
        }
        started = time.perf_counter()
        response = _api_post("/api/v1/queries", json=payload)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if response.status_code != 200:
            st.error(_error_text(response))
        else:
            raw = response.json()
            st.session_state["last_query"] = raw
    result = st.session_state.get("last_query")
    if result:
        st.markdown(f"**Status:** `{result['status']}` · **path:** `{result.get('selected_path')}` · **mode:** `{result['mode']}`")
        st.markdown(result.get("answer") or "_(no answer)_")
        if result.get("limitations"):
            st.warning("Limitations: " + "; ".join(result["limitations"]))
        usage = result.get("usage") or {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Retrieval rounds", usage.get("retrieval_rounds", 0))
        m2.metric("Tool calls", usage.get("tool_calls", 0))
        m3.metric("Elapsed (ms)", usage.get("latency_ms", 0))
        m4.metric("Tokens in/out", f"{usage.get('input_tokens', 0)}/{usage.get('output_tokens', 0)}")
        st.caption(f"Estimated cost: {usage.get('estimated_cost_usd') if usage.get('estimated_cost_usd') is not None else 'not configured'}")
        st.subheader("Citations")
        for citation in result.get("citations", []):
            with st.expander(f"[{citation['label']}] {citation['document_title']} · p.{citation['page_numbers']} · {citation['kind']}"):
                ev = _api_get(f"/api/v1/evidence/{result['run_id']}/{citation['evidence_id']}")
                if ev.status_code != 200:
                    st.error(_error_text(ev))
                    continue
                evb = ev.json()
                st.write(f"evidence_id: `{evb['evidence_id']}` · version: `{evb['version_id']}` · tool: `{evb.get('retrieval_tool')}`")
                if evb.get("text"):
                    st.text(evb["text"][:2500])
                if evb.get("artifact_url"):
                    artifact = _api_get(evb["artifact_url"])
                    if artifact.status_code == 200:
                        if artifact.headers.get("content-type", "").startswith("image/"):
                            st.image(artifact.content)
                        else:
                            st.json(artifact.json())
        if result.get("trace"):
            with st.expander("Sanitized decision trace (no hidden chain-of-thought)"):
                st.json(result["trace"])

with tab_eval:
    st.subheader("Evaluation comparison")
    response = _api_get("/api/v1/evaluation/latest")
    if response.status_code != 200:
        st.error(_error_text(response))
    elif not response.json().get("available"):
        st.info("No evaluation report published yet. Run `make eval` on the host to generate artifacts/eval and mount the artifacts folder.")
    else:
        report = response.json()
        cfg = report.get("configuration") or {}
        st.caption(f"Report generated {report.get('generated_at')} · dataset `{cfg.get('dataset')}` · items {cfg.get('item_count')} · repeats {cfg.get('repeats')} · config {str(cfg.get('config_fingerprint'))[:16]}")
        st.write("Model/config provenance:")
        st.json({"backends": cfg.get("backends"), "fingerprints": cfg.get("fingerprints"), "split_counts": cfg.get("split_counts")}, expanded=False)
        backends = cfg.get("backends") or {}
        if backends.get("llm") == "fixture":
            st.warning("These results were produced with deterministic fixture backends (simulation), not semantic model quality benchmarks.")
        rows = report.get("summary") or []
        overall = [r for r in rows if r.get("category") == "ALL"]
        categories = sorted({r.get("category") for r in rows if r.get("category") != "ALL"})
        st.dataframe(
            [{"mode": r["mode"], "category": r["category"], "n": r["n"], "correctness": r["correctness"], "completion": r["completion_rate"], "recall@8": r["recall_at_8"], "mrr": r["mrr"], "ndcg@8": r["ndcg_at_8"], "citation_valid": r["citation_validity"], "p95_ms": r["p95_latency_ms"], "errors": r["error_rate"]} for r in overall],
            use_container_width=True,
            hide_index=True,
        )
        category = st.selectbox("Category breakdown", ["ALL", *categories])
        st.dataframe([r for r in rows if (r.get("category") == category or category == "ALL")], use_container_width=True, hide_index=True)
        for note in report.get("notes") or []:
            st.caption(f"• {note}")
