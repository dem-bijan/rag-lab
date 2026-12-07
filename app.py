import hashlib
import math
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import datetime , timezone
from pathlib import Path
from typing import Literal
from fastapi import FastAPI , File , HTTPException ,UploadFile

from langchain_ollama import ChatOllama
from pydantic import BaseModel , Field
import embeddings
from ingest import OVERLAP , SIZE, extract, Row

HERE = Path(__file__).resolve().parent
DB = HERE
DB = HERE / "index.db"
CHAT_MODEL = "qwen3.5:2b"

MAX_BYTES = 25 * 1024 * 1024   # 25 MiB
MAX_PAGES = 500
MAX_PASSAGES = 3000
POOL = 20 
RRF_K = 60     

ABSTAIN = "I cannot answer this from the provided passages."
SYSTEM_PROMPT = f"""You answer questions using only the numbered passages you are given.
Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each sentence that states a fact, cite the passage ID(s) in square brackets, like [3] or [2][5].
- If the passages do not contain the answer, reply with exactly this sentence and nothing else:
{ABSTAIN}
- Answer in at most five sentences."""

app = FastAPI(title="RAG Lab — Ollama & LangChain")



def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con

def init_db() :
    with closing(db()) as con,con :
        con.execute("""CREATE TABLE IF NOT EXISTS collections(
            name TEXT PRIMARY KEY, filename TEXT, sha256 TEXT, pages INTEGER,
            passages INTEGER, embed_model TEXT, chunk_size INTEGER,
            overlap INTEGER, built_at TEXT)""")
        con.execute("CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT)")
        try:
            con.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                text, collection UNINDEXED, pid UNINDEXED, filename UNINDEXED,
                page UNINDEXED, tokenize='porter unicode61')""")
        except sqlite3.OperationalError as e:
            raise RuntimeError("This Python's SQLite has no FTS5 support. ""Use a Python build that includes FTS5.") from e


init_db()



def active_collection()->dict:
    with closing(db()) as con :
        row = con.execute("""SELECT c.* FROM state s JOIN collections c ON c.name = s.value WHERE s.key = 'active'""").fetchone()
    if row is None:
        raise HTTPException(503,"No index yet")
    row = dict(row)
    if row["embed_model"] != embeddings.MODEL:
        raise HTTPException(409, f"The index was built with {row['embed_model']} but "f"the embedding model is now {embeddings.MODEL}. ""Rebuild the index.")
    return row



def passages_by_id(collection: str , ids : list[int]) -> dict[int,dict]:
    with closing(db()) as con:
        rows = con.execute(
            f"SELECT pid, filename, page, text FROM passages WHERE collection = ? "
            f"AND pid IN ({','.join('?' * len(ids))})", [collection, *ids]).fetchall()
    return {int(r["pid"]): dict(r) for r in rows}















#------------------ Part 2













@app.post("/index")
def index_pdf(file: UploadFile = File(...)):
    filename = Path(file.filename or "attention.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400,"Upload a .pdf file")
    data = file.file.read(MAX_BYTES+1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413,"PDF is larger than limit")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400,"This is not a pdf file")
    

    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            rows,pages =extract(tmp.name ,filename , max_pages=MAX_PAGES)
        except ValueError as e:
            raise HTTPException(413,"Value rror")
        except Exception as e:
            raise HTTPException(422 ,"could not read the pdf")
        
    if not rows :
        raise HTTPException(422 , "No selectable text found")
    if len(rows) > MAX_PASSAGES:
        raise HTTPException(413,"Passages above the limit")
    

    sha = hashlib.sha256(data).hexdigest()
    collection= f"pdf_{sha[:16]}"
    t0 = time.perf_counter()
    try:
        embeddings.build(collection,rows)
    except Exception as e:
        raise HTTPException(503, f"Embedding failed ({e}). Is Ollama running, and does "f"`ollama list` show {embeddings.MODEL}?") 
    


    with closing(db()) as con, con:
        con.execute("DELETE FROM passages WHERE collection = ?", [collection])
        con.executemany(
            "INSERT INTO passages(text, collection, pid, filename, page) VALUES (?,?,?,?,?)",[(text, collection, pid, fname, page)for pid, (fname, page, text) in enumerate(rows, 1)])
        con.execute("INSERT OR REPLACE INTO collections VALUES (?,?,?,?,?,?,?,?,?)",[collection, filename, sha, pages, len(rows), embeddings.MODEL,SIZE, OVERLAP, datetime.now(timezone.utc).isoformat(timespec="seconds")])
        con.execute("INSERT OR REPLACE INTO state VALUES ('active', ?)", [collection])
    return {"filename": filename, "collection": collection, "pages": pages,
            "passages": len(rows), "sha256": sha,
            "seconds": round(time.perf_counter() - t0, 1)}




@app.get("/status")
def status():
    try:
        active = active_collection()
    except HTTPException:
        active = None
    return {"active": active, "embed_model": embeddings.MODEL, "chat_model": CHAT_MODEL}





#------------------Part 3

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["dense", "hybrid"] = "dense"
    k: int = Field(4, ge=1, le=10)
    mmr: bool = False
    weight: float = Field(0.7, ge=0.0, le=1.0)   # only used when mmr is true


STOPWORDS = set("""a an and are as at be but by can do does did for from has have how
i in into is it its may me my of on or our so than that the their them then there
these they this to too was we were what when where which who whom why will with
would you your about also each other both""".split())


def keyword_search(collection: str, question: str, limit: int) -> list[int]:
    terms = [t for t in dict.fromkeys(re.findall(r"[a-z0-9]+", question.lower()))
             if t not in STOPWORDS and len(t) > 1]
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in terms)
    with closing(db()) as con:
        rows = con.execute("""SELECT pid FROM passages WHERE passages MATCH ?
                              AND collection = ? ORDER BY bm25(passages) LIMIT ?""",
                           [match, collection, limit]).fetchall()
    return [int(r["pid"]) for r in rows]


def fuse(ranked_lists: list[list[int]]) -> dict[int, float]:

    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked, 1):
            scores[pid] = scores.get(pid, 0.0) + 1 / (RRF_K + rank)
    return scores


def unit(v) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [float(x) / norm for x in v]


def diversify(pool: list[int], scores: dict[int, float],vectors: dict[int, list[float]], k: int, weight: float) -> list[int]:

    remaining = list(pool)
    selected: list[int] = []
    penalty = {i: 0.0 for i in pool}
    while remaining and len(selected) < k:
        def objective(i):
            return weight * scores[i] / scores[pool[0]] - (1 - weight) * penalty[i]
        best = max(remaining, key=objective)
        selected.append(best)
        remaining.remove(best)
        if len(selected) < k:
            for i in remaining:
                cosine = sum(a * b for a, b in zip(vectors[i], vectors[best], strict=True))
                penalty[i] = max(penalty[i], cosine)
    return selected


def select(q: Query) -> tuple[list[dict], dict]:
    """Shared by /retrieve and /ask: the passages and the run metadata."""
    active = active_collection()
    collection = active["name"]
    store = embeddings.open_store(collection)
    try:
        hits = store.similarity_search_with_score(q.question, k=min(POOL, active["passages"]))
    except Exception as e:
        raise HTTPException(503, f"Search failed ({e}). Is Ollama running, and does "
                                 f"`ollama list` show {embeddings.MODEL}?")
    dense = [int(doc.metadata["pid"]) for doc, _ in hits]
    keyword = keyword_search(collection, q.question, POOL) if q.mode == "hybrid" else []

    scores = fuse([dense, keyword] if q.mode == "hybrid" else [dense])
    pool = sorted(scores, key=lambda pid: -scores[pid])[:POOL]

    if q.mmr and pool:
        got = store.get(ids=[str(p) for p in pool], include=["embeddings"])
        vectors = {int(i): unit(v) for i, v in zip(got["ids"], got["embeddings"])}
        chosen = diversify(pool, scores, vectors, q.k, q.weight)
    else:
        chosen = pool[:q.k]

    text = passages_by_id(collection, chosen)
    passages = [{
        "id": pid,
        "filename": text[pid]["filename"],
        "page": int(text[pid]["page"]),
        "excerpt": text[pid]["text"],
        "base_rank": pool.index(pid) + 1,
        "dense_rank": dense.index(pid) + 1 if pid in dense else None,
        "keyword_rank": keyword.index(pid) + 1 if pid in keyword else None,
        "fusion_score": round(scores[pid], 6),
    } for pid in chosen]
    run = {"filename": active["filename"], "collection": collection,
           "mode": q.mode, "k": q.k, "mmr": q.mmr,
           "weight": q.weight if q.mmr else None,
           "candidates": pool,
           "embed_model": embeddings.MODEL, "chat_model": CHAT_MODEL}
    return passages, run


@app.post("/retrieve")
def retrieve(q: Query):
    passages, run = select(q)
    return {"question": q.question, "passages": passages, "run": run}









#------Part4


# ------------------------------------------------------------- generation ---

def check_answer(answer: str, allowed: set[int]) -> tuple[str, str | None, list[int]]:
    cited = [int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
             for n in group.split(",")]
    cited = list(dict.fromkeys(cited))
    if ABSTAIN.lower().rstrip(".") in answer.lower():
        return "abstained", None, cited
    if not cited:
        return "rejected", "The answer cites no passage.", cited
    unknown = [c for c in cited if c not in allowed]
    if unknown:
        return "rejected", f"The answer cites IDs that were not retrieved: {unknown}.", cited
    return "answered", None, cited


@app.post("/ask")
def ask(q: Query):
    passages, run = select(q)
    context = "\n\n".join(f"[{p['id']}] ({p['filename']}, page {p['page']})\n{p['excerpt']}"
                          for p in passages)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0, seed=0, num_ctx=8192,
                     reasoning=False, client_kwargs={"timeout": 600})
    t0 = time.perf_counter()
    try:
        reply = llm.invoke([("system", SYSTEM_PROMPT),
                            ("human", f"Passages:\n\n{context}\n\nQuestion: {q.question}")])
    except Exception as e:
        raise HTTPException(503, f"Chat model failed ({e}). Is Ollama running, and does "
                                 f"`ollama list` show {CHAT_MODEL}? For a timeout, try "
                                 "fewer passages.")
    answer = re.sub(r"<think>.*?</think>", "", str(reply.content), flags=re.S).strip()
    status_, reason, cited = check_answer(answer, {p["id"] for p in passages})
    return {"question": q.question, "answer": answer, "status": status_,
            "reason": reason, "cited_ids": cited, "passages": passages, "run": run,
            "seconds": round(time.perf_counter() - t0, 1)}


    