# Rex — AI Voice Mentor

> Talk to your documents. Rex reads your PDFs and answers questions in a natural voice — in real time.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-teal)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Screenshots

<!-- Upload your screenshots to GitHub and replace these paths -->
![Rex UI - Idle](assets/screenshot1.png)
![Rex UI - Listening](assets/screenshot2.png)
![Rex UI - Speaking](assets/screenshot3.png)

---

## What is Rex?

Rex is a voice-first AI mentor that answers questions based on documents you provide. Drop in any PDFs — study material, manuals, research papers, internal docs — and Rex will read them, understand them, and answer your questions out loud in a natural voice.

No typing. No searching. Just speak, and Rex responds.

---

## How it works

> *You speak → Rex listens → searches your documents → responds in a natural voice*

| State | What happens |
|---|---|
| 🔵 Listening | VAD detects your speech, streams audio to OpenAI |
| 🟡 Thinking | RAG pipeline retrieves the most relevant passages from your docs |
| 🟢 Speaking | Cartesia TTS streams the answer back in a natural voice |

---

## Architecture

```
Browser (mic audio)
    │
    ▼
FastAPI WebSocket Server (server.py)
    ├──► OpenAI Realtime API  (gpt-4o-realtime)   — speech-to-text + LLM
    └──► Cartesia TTS API     (sonic-3)            — voice output
              │
              ▼
         RAG Engine (rag_engine.py)
              ├── Dense Vector Search    (ChromaDB + text-embedding-3-large)
              ├── BM25 Keyword Search
              ├── HyDE Vector Search     (hypothetical question embeddings)
              ├── Reciprocal Rank Fusion (merges all 3 retrievers)
              ├── FlashRank Reranking    (ms-marco-MiniLM-L-12-v2)
              └── MMR Deduplication
```

---

## RAG Pipeline

The retrieval pipeline runs 7 stages on every query:

1. **Query Expansion** — rewrites your question into 3 variants using GPT-4o-mini
2. **Multi-Retriever Search** — dense vector + BM25 + HyDE, 12 results each
3. **Reciprocal Rank Fusion** — merges all 3 ranked lists mathematically
4. **Parent-Child Resolution** — returns full context chunks, not just snippets
5. **FlashRank Cross-Encoder** — reranks top 20 results with a neural reranker
6. **MMR Deduplication** — removes near-duplicate passages (λ=0.7)
7. **Context Assembly** — formats final passages with source attribution

Result cache with 1-hour TTL. Async with live "thinking" status streamed to the UI.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn + Gunicorn |
| LLM | OpenAI GPT-4o Realtime API |
| TTS | Cartesia Sonic-3 |
| Embeddings | OpenAI text-embedding-3-large |
| Vector DB | ChromaDB |
| Keyword Search | BM25 (rank_bm25) |
| Reranker | FlashRank (ms-marco-MiniLM-L-12-v2) |
| Frontend | Vue 3 (CDN) + Three.js + vanilla CSS |
| PDF Parsing | LangChain + PyPDF |

---

## Setup

### 1. Clone & install

```bash
git clone https://github.com/yourusername/rex-voice-mentor.git
cd rex-voice-mentor
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in your API keys
```

```env
OPENAI_API_KEY=sk-...
CARTESIA_API_KEY=sk_car_...
CARTESIA_VOICE_ID=1259b7e3-cb8a-43df-9446-30971a46b8b0
```

### 3. Add your PDFs

Drop any PDF files into the `data/` folder. Rex will read all of them.

### 4. Build the knowledge base

```bash
python ingest.py
```

Runs once. Builds all 4 indexes (dense vectors, HyDE, BM25, parent chunks).
Takes 5–15 minutes depending on PDF size.

### 5. Start the server

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` and click **Initiate Session**.

---

## Project Structure

```
rex/
├── server.py          # FastAPI WebSocket server
├── rag_engine.py      # Full RAG pipeline
├── ingest.py          # One-time knowledge base builder
├── requirements.txt
├── .env               # API keys (not committed)
├── data/              # Drop your PDFs here
└── static/
    └── index.html     # Vue 3 frontend (single file)
```

---

## Features

- 🎙️ **Voice-first** — no typing, works like a phone call
- 📄 **Document-grounded** — answers come from your own PDFs, not hallucinated
- ⚡ **Interrupt-safe** — speak mid-answer to redirect Rex instantly
- 💾 **Session memory** — remembers last 20 turns of conversation
- 🔁 **Works with any PDFs** — swap the `data/` folder for any domain
- 📊 **Query analytics** — every query logged to CSV with latency metrics
- 🌐 **Zero build frontend** — single HTML file, no npm, no bundler

---

## Voice Options (Cartesia)

Change `CARTESIA_VOICE_ID` in `.env` to switch voices:

| Voice ID | Style |
|---|---|
| `1259b7e3-...` | Confident Indian male (default) |
| `11a65823-...` | Calm Hindi male (narration style) |
| `a3520e53-...` | Warm Hinglish female |

Browse all voices at [play.cartesia.ai](https://play.cartesia.ai)

---

## License

MIT