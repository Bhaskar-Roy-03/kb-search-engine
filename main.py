import os
import uuid
import math
import re
from pathlib import Path
from typing import List, Dict, Optional
from collections import Counter

import google.generativeai as genai
import numpy as np
import faiss
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pdfplumber

# ── Config ────────────────────────────────────────────────────────────────────
UPLOAD_DIR    = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

CHUNK_SIZE    = 400     # words per chunk
CHUNK_OVERLAP = 80      # word overlap between chunks
EMBED_DIM     = 1024    # TF-IDF projection dimension
GEMINI_MODEL  = "gemini-2.0-flash"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    print("⚠️  WARNING: GEMINI_API_KEY not set. Set it before querying.")

genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel(GEMINI_MODEL)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="KB Search Engine", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory store ───────────────────────────────────────────────────────────
chunks:    List[Dict]          = []   # {id, text, source, chunk_idx}
vectors:   List[np.ndarray]   = []
index:     Optional[faiss.IndexFlatIP] = None
documents: Dict[str, str]     = {}   # filename -> full extracted text

# ── TF-IDF embedder (no external embedding API needed) ────────────────────────
_vocab: Dict[str, int] = {}
_idf:   np.ndarray     = np.array([])
_PROJ:  Optional[np.ndarray] = None  # seeded random projection matrix


def _build_vocab(all_texts: List[str]):
    """Build vocabulary + IDF weights + random projection from corpus."""
    global _vocab, _idf, _PROJ
    df: Counter = Counter()
    for t in all_texts:
        tokens = set(re.findall(r"[a-z]+", t.lower()))
        df.update(tokens)
    top_terms = [w for w, _ in df.most_common(8000)]
    _vocab = {w: i for i, w in enumerate(top_terms)}
    N = len(all_texts)
    _idf = np.array(
        [math.log((N + 1) / (df[w] + 1)) + 1 for w in top_terms],
        dtype=np.float32,
    )
    rng  = np.random.default_rng(42)
    _PROJ = rng.standard_normal((len(top_terms), EMBED_DIM)).astype(np.float32)


def _embed_one(text: str) -> np.ndarray:
    """TF-IDF vector → random projection → L2-normalised."""
    tokens = re.findall(r"[a-z]+", text.lower())
    tf = Counter(tokens)
    v  = np.zeros(len(_vocab), dtype=np.float32)
    for w, c in tf.items():
        if w in _vocab:
            v[_vocab[w]] = c
    if _idf.size:
        v *= _idf
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    proj = v @ _PROJ if _PROJ is not None else np.zeros(EMBED_DIM, dtype=np.float32)
    n2   = np.linalg.norm(proj)
    return proj / n2 if n2 > 0 else proj


def _embed(texts: List[str]) -> np.ndarray:
    return np.stack([_embed_one(t) for t in texts])


# ── Core helpers ──────────────────────────────────────────────────────────────

def extract_text(path: Path, filename: str) -> str:
    """Extract raw text from PDF or plain text file."""
    if filename.lower().endswith(".pdf"):
        parts = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    parts.append(t)
        return "\n".join(parts)
    return path.read_text(errors="replace")


def chunk_text(text: str, source: str) -> List[Dict]:
    """Sliding-window word-level chunking."""
    words = text.split()
    step  = CHUNK_SIZE - CHUNK_OVERLAP
    result = []
    for i, start in enumerate(range(0, len(words), step)):
        chunk_words = words[start: start + CHUNK_SIZE]
        if not chunk_words:
            break
        result.append({
            "id":        str(uuid.uuid4()),
            "text":      " ".join(chunk_words),
            "source":    source,
            "chunk_idx": i,
        })
    return result


def rebuild_index():
    """Rebuild FAISS index from current vectors list."""
    global index
    if not vectors:
        index = None
        return
    mat   = np.stack(vectors).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat  /= np.maximum(norms, 1e-9)
    idx   = faiss.IndexFlatIP(EMBED_DIM)
    idx.add(mat)
    index = idx


def retrieve(query: str, top_k: int = 5) -> List[Dict]:
    """Return top-K most relevant chunks for the query."""
    if index is None or not chunks:
        return []
    qvec = _embed([query]).astype(np.float32)
    qvec /= max(np.linalg.norm(qvec), 1e-9)
    scores, idxs = index.search(qvec, min(top_k, len(chunks)))
    results = []
    for score, i in zip(scores[0], idxs[0]):
        if i < 0:
            continue
        c = chunks[i].copy()
        c["score"] = float(score)
        results.append(c)
    return results


def synthesize(query: str, context_chunks: List[Dict]) -> str:
    """Call Gemini to synthesise an answer from retrieved chunks."""
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}, chunk {c['chunk_idx']}]\n{c['text']}"
        for c in context_chunks
    )
    prompt = f"""You are a precise knowledge-base assistant.
Answer the user's question using ONLY the provided document excerpts.
If the answer is not found in the excerpts, say so honestly.

<documents>
{context}
</documents>

User question: {query}

Give a clear, concise answer. Cite sources inline as (Source: filename)."""

    response = gemini.generate_content(prompt)
    return response.text


# ── Pydantic models ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer:  str
    sources: List[Dict]
    query:   str


# ── API routes ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status":    "ok",
        "chunks":    len(chunks),
        "documents": list(documents.keys()),
    }


@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    global chunks, vectors

    new_chunks: List[Dict] = []

    for file in files:
        path    = UPLOAD_DIR / file.filename
        content = await file.read()
        path.write_bytes(content)

        text = extract_text(path, file.filename)
        documents[file.filename] = text

        doc_chunks = chunk_text(text, file.filename)
        new_chunks.extend(doc_chunks)

    # Rebuild vocabulary over ALL chunks (old + new)
    chunks.extend(new_chunks)
    _build_vocab([c["text"] for c in chunks])

    # Re-embed everything after vocab rebuild
    vectors = list(_embed([c["text"] for c in chunks]))
    rebuild_index()

    return {
        "message":      f"Ingested {len(files)} file(s) → {len(chunks)} total chunks",
        "files":        [f.filename for f in files],
        "total_chunks": len(chunks),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not chunks:
        raise HTTPException(status_code=400, detail="No documents ingested yet.")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured.")

    retrieved = retrieve(req.query, req.top_k)

    try:
        answer = synthesize(req.query, retrieved)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini error: {str(e)}")

    sources = [
        {
            "source":    c["source"],
            "chunk_idx": c["chunk_idx"],
            "score":     round(c["score"], 4),
            "excerpt":   c["text"][:300] + "...",
        }
        for c in retrieved
    ]
    return QueryResponse(answer=answer, sources=sources, query=req.query)


@app.get("/documents")
def list_documents():
    return {"documents": [{"name": k, "chars": len(v)} for k, v in documents.items()]}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    global chunks, vectors
    if filename not in documents:
        raise HTTPException(status_code=404, detail="Document not found.")
    del documents[filename]
    chunks  = [c for c in chunks if c["source"] != filename]
    vectors = list(_embed([c["text"] for c in chunks])) if chunks else []
    rebuild_index()
    return {"message": f"Deleted '{filename}' and rebuilt index."}


# ── Serve frontend (index.html in same folder) ────────────────────────────────
@app.get("/")
def serve_frontend():
    html = Path("index.html")
    if html.exists():
        return FileResponse(str(html))
    return {"message": "Backend running. Open index.html in your browser."}
