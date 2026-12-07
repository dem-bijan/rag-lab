import csv
import os
from datetime import datetime
from pathlib import Path

import requests
import streamlit as st

API = os.environ.get("RAG_API", "http://127.0.0.1:8000")
TRIALS = Path(__file__).resolve().parent / "trials.csv"
TRIAL_FIELDS = ["timestamp", "question_id", "question", "config", "mode", "mmr",
                "weight", "k", "status", "selected_ids", "base_ranks", "pages",
                "distinct_pages", "candidates", "answer", "facts_in_evidence",
                "facts_cited_correctly", "extra_unsupported_claims", "q3_outcome",
                "supporting_phrases", "notes"]

st.set_page_config(page_title="RAG Lab", layout="wide")


def call(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, API + path, timeout=900, **kwargs)
    except requests.ConnectionError:
        st.error("The backend is not running. In another terminal run:\n\n"
                 "`python -m uvicorn app:app --host 127.0.0.1 --port 8000`")
        st.stop()
    except requests.Timeout:
        st.error("The request timed out. Try a shorter question or fewer passages.")
        return None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"{r.status_code}: {detail}")
        return None
    return r.json()


def log_trial(res: dict, question_id: str) -> None:
    run = res["run"]
    config = (f"{run['mode']}+mmr@{run['weight']:.2f}" if run["mmr"] else run["mode"])
    pages = [f"{p['filename']}:p{p['page']}" for p in res["passages"]]
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question_id": question_id, "question": res["question"], "config": config,
        "mode": run["mode"], "mmr": run["mmr"], "weight": run["weight"] or "",
        "k": run["k"], "status": res.get("status", "passages only"),
        "selected_ids": " ".join(str(p["id"]) for p in res["passages"]),
        "base_ranks": " ".join(str(p["base_rank"]) for p in res["passages"]),
        "pages": " ".join(pages), "distinct_pages": len(set(pages)),
        "candidates": " ".join(map(str, run["candidates"])),
        "answer": res.get("answer", ""),
    }
    new = not TRIALS.exists() or TRIALS.stat().st_size == 0
    with TRIALS.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


with st.sidebar:
    st.header("Source")
    pdf = st.file_uploader("Choose a local PDF", type=["pdf"])
    if st.button("Index PDF", disabled=pdf is None, width="stretch"):
        with st.spinner("Extracting, chunking and embedding… (a minute or two on CPU)"):
            res = call("POST", "/index",
                       files={"file": (pdf.name, pdf.getvalue(), "application/pdf")})
        if res:
            st.session_state.pop("result", None)
            st.success(f"Indexed **{res['filename']}**: {res['passages']} passages "
                       f"from {res['pages']} pages in {res['seconds']} s.")

    status = call("GET", "/status")
    active = status["active"] if status else None
    if active:
        st.info(f"**Active:** {active['filename']}  \n"
                f"{active['passages']} passages · {active['pages']} pages  \n"
                f"{active['chunk_size']}-word chunks, {active['overlap']}-word overlap")
    else:
        st.warning("No PDF indexed yet.")
    if status:
        st.caption(f"Embedding: `{status['embed_model']}`  \nChat: `{status['chat_model']}`")

st.title("RAG Lab — ask a PDF")
question = st.text_area("Question", key="question", height=80,
                        placeholder="Why does the Transformer decoder mask future positions?")
c1, c2 = st.columns(2)
k = c1.slider("Passages", 1, 10, 4, key="k")
action = c2.radio("Output", ["Passages only", "Answer with sources"],
                  horizontal=True, key="action")

mode, mmr, weight = "dense", False, 0.7
bonus = st.checkbox("Bonus: advanced retrieval (hybrid search + MMR)", key="bonus")
if bonus:
    b1, b2, b3 = st.columns(3)
    mode = b1.radio("Search", ["dense", "hybrid"], index=1, horizontal=True, key="mode")
    mmr = b2.checkbox("MMR diversity reranking", key="mmr")
    weight = b3.slider("MMR weight", 0.0, 1.0, 0.7, 0.05, key="weight", disabled=not mmr)

if st.button("Run", type="primary", key="run",
             disabled=not (question.strip() and active)):
    body = {"question": question.strip(), "mode": mode, "k": k,
            "mmr": mmr, "weight": round(weight, 2)}
    route = "/retrieve" if action == "Passages only" else "/ask"
    with st.spinner("Searching…" if route == "/retrieve" else
                    "Searching and generating… (can take a while on CPU)"):
        res = call("POST", route, json=body)
    if res:
        st.session_state.result = res

res = st.session_state.get("result")
if res:
    st.divider()
    st.caption(f"Question: {res['question']}")
    if "answer" in res:
        st.subheader("Answer")
        if res["status"] == "answered":
            st.success(f"Answered in {res['seconds']} s · cites {res['cited_ids']}")
        elif res["status"] == "abstained":
            st.info(f"The model abstained ({res['seconds']} s).")
        else:
            st.error(f"Rejected: {res['reason']} The raw output is shown for inspection.")
        st.markdown(res["answer"])

    st.subheader(f"Evidence · {len(res['passages'])} passages")
    for p in res["passages"]:
        with st.container(border=True):
            ranks = f"base rank {p['base_rank']}"
            if res["run"]["mode"] == "hybrid":
                ranks += (f" · dense {p['dense_rank'] or '–'}"
                          f" · keyword {p['keyword_rank'] or '–'}")
            st.markdown(f"**[{p['id']}]** {p['filename']} · **page {p['page']}** · {ranks}")
            st.text(p["excerpt"])

    with st.expander("Run metadata"):
        st.json(res["run"])

    if bonus:
        q1, q2 = st.columns([1, 3])
        qid = q1.text_input("Question ID for the worksheet", value="Q1", key="qid")
        if q2.button("Append this run to trials.csv", key="log"):
            log_trial(res, qid)
            st.toast(f"Saved to {TRIALS.name}. Fill in the scoring columns by hand.")
