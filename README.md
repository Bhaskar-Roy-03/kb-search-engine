# 🔍 Knowledge-Base Search Engine

> Upload PDFs or text files — then ask questions in plain English. Answers are synthesised by **Gemini 2.0 Flash** using Retrieval-Augmented Generation (RAG).

---

## 🎥 Demo Video

▶️ [Click here to watch the demo](https://drive.google.com/file/d/1Po76YZ0GRfrJ_iYxY4ThnBAUcEh2PVqV/view?usp=drive_link)

---

## 📁 Project Structure

```
kb-search-engine/
├── main.py            ← FastAPI backend (RAG pipeline)
├── index.html         ← Frontend UI (no build step needed)
├── requirements.txt   ← Python dependencies
├── start.bat          ← One-click Windows launcher
├── uploads/           ← Uploaded files (auto-created)
└── README.md
```

---

## 🚀 Quick Start (Windows)

### Option A — One-click launcher
```
Double-click  start.bat
```
It will set up the venv, install packages, ask for your API key, and start the server.

---

### Option B — Manual

**1. Create & activate virtual environment**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**2. Install dependencies**
```powershell
pip install -r requirements.txt
```

**3. Set your Gemini API key**
```powershell
$env:GEMINI_API_KEY = "AIza..."
```
> Get a free key at → https://aistudio.google.com/app/apikey

**4. Start the backend**
```powershell
uvicorn main:app --reload --port 8000
```

**5. Open the frontend**

Just open `index.html` in your browser (double-click it).  
You can also paste your API key directly in the sidebar of the UI.

---

## 🏗 How It Works

```
Documents (PDF/TXT)
       │
       ▼
  Extract text
  (pdfplumber)
       │
       ▼
  Sliding-window
  chunking (400w)
       │
       ▼
  TF-IDF embed
  → FAISS index
       │
  User query
       │
       ▼
  Embed query
  → FAISS top-K
       │
       ▼
  Gemini 2.0 Flash
  (RAG synthesis)
       │
       ▼
  Answer + sources
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Upload & index documents |
| `POST` | `/query`  | Query across documents |
| `GET`  | `/documents` | List indexed documents |
| `DELETE` | `/documents/{filename}` | Remove a document |
| `GET`  | `/health` | Backend health + chunk count |

### Example: Ingest
```bash
curl -X POST http://localhost:8000/ingest -F "files=@report.pdf"
```

### Example: Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the project deadline?", "top_k": 5}'
```

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | **Required.** Your Google AI Studio key |
| `CHUNK_SIZE` | 400 | Words per chunk |
| `CHUNK_OVERLAP` | 80 | Overlap between chunks |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Model used for synthesis |

---

## 🛠 Tech Stack

- **Backend**: FastAPI + Uvicorn
- **Retrieval**: TF-IDF embeddings → FAISS (cosine similarity)
- **PDF parsing**: pdfplumber
- **LLM synthesis**: Google Gemini 2.0 Flash
- **Frontend**: Vanilla HTML/CSS/JS (zero build step)

---

## 📝 Notes

- All data is in-memory — restarting the server clears the index. Re-upload your documents after restart.
- The FutureWarning about Python 3.10 from google-api-core is harmless.
- For production use, swap TF-IDF embeddings for `text-embedding-004` (Google's embedding API).
