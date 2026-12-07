"""LangChain embeddings and the persistent Chroma vector store.

Chroma calls the embedding model itself: when documents are added (to embed
the passages) and when searching (to embed the question).
"""
import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")   # keep Chroma fully local

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma"
BATCH = 32   


def open_store(collection: str) -> Chroma:
    return Chroma(collection_name=collection,persist_directory=str(CHROMA_DIR),embedding_function=OllamaEmbeddings(model=MODEL),collection_metadata={"hnsw:space": "cosine"})


def build(collection: str, rows) -> Chroma:
    open_store(collection).delete_collection()
    store = open_store(collection)
    for start in range(0, len(rows), BATCH):
        docs = [Document(page_content=text,metadata={"filename": filename, "page": page,"pid": start + i + 1})
                for i, (filename, page, text) in enumerate(rows[start:start + BATCH])]
        store.add_documents(docs, ids=[str(d.metadata["pid"]) for d in docs])
    return store    