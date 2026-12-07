# RAG Lab 2 (Ollama + LangChain)

Lab 2 of the course. It's a local RAG app: you give it a PDF, ask a question, and it answers using passages from the PDF and tells you which page each part of the answer comes from. Everything runs locally with Ollama, no API key needed.

I used the "Attention Is All You Need" paper for testing: https://arxiv.org/abs/1706.03762

## Setup

You need Python 3.12 and Ollama. First get the models:

```
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:2b
```

Then the venv and the packages:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The PDF isn't in the repo. Download it into the project folder:

```
curl -L -o attention.pdf https://arxiv.org/pdf/1706.03762
```

## How to run

You need two terminals, with the venv activated in both.

Backend:
```
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Frontend:
```
python -m streamlit run ui_streamlit.py --server.address 127.0.0.1
```

I had another project already using port 8000. If that happens to you, run uvicorn with `--port 8001` and put `RAG_API=http://127.0.0.1:8001` in front of the streamlit command.

You can also test the API directly at http://127.0.0.1:8000/docs

## Using it

In the sidebar, pick the PDF and click Index PDF. For the paper it gives 15 pages / 50 passages, and it takes around 2 min on my laptop (CPU only). Don't click twice, it starts the indexing over.

Then type a question and set the number of passages (I used 4). Choose "Passages only" to just see what was retrieved, or "Answer with sources" to also get an answer from the model. The numbers in brackets in the answer are passage ids, and the evidence cards under the answer show the page for each one.

Questions I tested:
- Why does the Transformer decoder mask future positions?
- Why does the Transformer need positional encodings?
- How long did training take on my laptop yesterday? (the paper obviously can't answer this, the point is to check that the model says so instead of making something up)

## Files

- `ingest.py` reads the PDF page by page (pypdf) and splits each page into chunks of 160 words with a 32-word overlap. Chunks stay inside one page so we always know the page number.
- `embeddings.py` embeds the chunks with qwen3-embedding and saves them in Chroma (the `chroma/` folder).
- `app.py` is the FastAPI backend, with `/index`, `/retrieve`, `/ask` and `/status`. It also has a small SQLite db (`index.db`) that remembers which PDF is active and is used for keyword search.
- `ui_streamlit.py` is the interface.

Why 160/32: 160 words is about a paragraph, and with the overlap, a sentence that gets cut at the end of a chunk is still complete in the next one. The chat model runs at temperature 0, so the same question gives the same answer every time. It's told to only use the passages and to reply "I cannot answer this from the provided passages." if the answer isn't there. The app then marks each answer as answered, abstained or rejected (rejected = no citation, or a citation to a passage it wasn't given).

## Bonus part

The bonus checkbox adds hybrid search (embeddings + keyword search, combined with reciprocal rank fusion) and MMR, which tries not to pick several passages that say the same thing. At weight 1, MMR gives exactly the same order as hybrid; a lower weight means more diverse passages. The "Append this run to trials.csv" button saves a run for the worksheet.

## Problems I had

- Got 404 on /retrieve and /ask right after adding them. uvicorn doesn't reload by itself, so you have to restart it.
- Got 405 when I opened /index in the browser. The browser sends a GET and the route only accepts a POST with a file, so use /docs or the UI instead.
- 503 means nothing is indexed yet, or Ollama isn't running, or a model is missing.
- 409 means the embedding model changed since indexing. Index the PDF again.

## Limitations

- Tables don't extract well. Table 3 (page 9) comes out as a long list of numbers.
- An answer counts as "answered" if it has at least one valid citation, even if some sentences have none, so you still have to check it yourself.
- Keyword search only really works for English.
- Max 25 MB / 500 pages / 3000 passages per PDF.
- To reset everything, stop the backend and delete `chroma/` and `index.db`.
