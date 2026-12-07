from os import stat
import sys
from pathlib import Path

from pypdf import PdfReader



SIZE = 160   # nbr mots par batch
OVERLAP = 32

Row =  tuple[str , int ,str]

def chunks(text: str, size: int = SIZE, overlap: int = OVERLAP) -> list[str]:
    if not 0 <= overlap <= size:
        raise ValueError("ovrlap errone")
    words = text.split()
    step = size - overlap
    out = []
    for start in range(0,len(words),step):
        out.append(" ".join(words[start:start+size]))
        if start + size >= len(words):
            break
    return out

def extract(path, filename: str | None = None,max_pages: int | None = None) -> tuple[list[Row], int]:
    path =  Path(path)
    filename  = filename or path.name
    reader = PdfReader(path)
    if reader.is_encrypted:
        reader.decrypt("")
    if max_pages is not None and len(reader.pages) > max_pages:
        raise ValueError("Pdf has more pages")
    rows : list[Row] = []
    for page_number , page in enumerate(reader.pages,1):
        for passage in chunks(page.extract_text() or ""):
            rows.append((filename,page_number,passage)) 
    return rows, len(reader.pages)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python ingest.py file.pdf")
    rows, pages = extract(sys.argv[1])
    print(f"{pages} pages, {len(rows)} passages "
          f"({SIZE}-word windows, {OVERLAP}-word overlap)")
    for filename, page, passage in rows[:3]:
        print(f"\n--- {filename} · page {page} · {len(passage.split())} words ---")
        print(passage[:400] + ("…" if len(passage) > 400 else ""))
