# ⚡ AI Engineering Assistant — RAG Chatbot

> A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that helps engineering students answer technical questions using knowledge retrieved from uploaded PDF documents.
>
> **Engineered by Divyansh Rajput**

---

## 📐 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│              USER INTERFACE (Streamlit — Ultra Futuristic UI)        │
│   [Upload PDF]  ──►  [Chat Input]  ──►  [Answer + Source Citations] │
└────────────────────────────┬────────────────────────────────────────┘
                             │
         ┌───────────────────▼──────────────────────┐
         │              RAG PIPELINE                 │
         │  ┌─────────────┐    ┌──────────────────┐  │
         │  │  Retrieval  │    │  LLM (Groq /     │  │
         │  │   System    │───►│  OpenAI /        │  │
         │  └──────┬──────┘    │  HuggingFace)    │  │
         └─────────┼───────────└──────────────────┘──┘
                   │
     ┌─────────────▼──────────────┐
     │      FAISS Vector Store    │
     │   (cosine similarity on    │
     │    normalised embeddings)  │
     └─────────────┬──────────────┘
                   │
     ┌─────────────▼──────────────┐
     │  Embedding Generator       │
     │  (sentence-transformers    │
     │   all-MiniLM-L6-v2)       │
     └─────────────┬──────────────┘
                   │
     ┌─────────────▼──────────────┐
     │  Document Ingestion        │
     │  PDF → clean → chunks      │
     │  (RecursiveCharacterSplit) │
     └────────────────────────────┘
```

---

## 📁 Folder Structure

```
ai-engineering-assistant/
│
├── src/
│   ├── config.py          # All tunable parameters
│   ├── ingestion.py       # PDF loading, cleaning, chunking
│   ├── embeddings.py      # Sentence-Transformer encoding + LRU cache
│   ├── vector_store.py    # FAISS index management
│   ├── retrieval.py       # Semantic search + deduplication
│   ├── rag_pipeline.py    # LangChain LCEL prompt + LLM integration
│   └── chatbot.py         # Stateful multi-turn conversation memory
│
├── api/
│   └── main.py            # FastAPI REST backend
│
├── tests/
│   └── evaluate.py        # RAG evaluation metrics suite
│
├── data/                  # Place PDFs here for batch ingestion
├── embeddings/            # Persisted FAISS index files (auto-created)
├── models/                # Optional local model weights
│
├── app.py                 # Streamlit entry point (Ultra Futuristic UI)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## ⚡ Quick Start (Windows)

### 1. Extract & Open in VS Code
- Extract the ZIP to a simple path like `C:\Projects\ai-engineering-assistant`
- Open VS Code → **File → Open Folder** → select the folder

### 2. Create Virtual Environment
```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```powershell
pip install langchain langchain-core langchain-community langchain-openai langchain-text-splitters langchain-huggingface langchain-groq sentence-transformers faiss-cpu pypdf numpy streamlit fastapi uvicorn python-multipart pandas pydantic python-dotenv tqdm
```

### 4. Configure Environment
```powershell
New-Item -Path . -Name ".env" -ItemType "file" -Force
notepad .env
```

Paste one of the following based on your preferred LLM:

**Groq (Free & Fast — Recommended):**
```
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

**OpenAI:**
```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk_your_key_here
OPENAI_MODEL=gpt-3.5-turbo
```

**HuggingFace (Free):**
```
LLM_PROVIDER=huggingface
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here
HF_MODEL_ID=google/flan-t5-large
```

### 5. Run the App
```powershell
python -m streamlit run app.py
```

Open **http://localhost:8501** in your browser. 🎉

---

## 🔑 Getting Free API Keys

| Provider | URL | Notes |
|----------|-----|-------|
| **Groq** (Recommended) | [console.groq.com](https://console.groq.com) | 100% free, very fast |
| **HuggingFace** | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) | Free, weaker answers |
| **OpenAI** | [platform.openai.com](https://platform.openai.com) | Paid (~$5 credit to start) |

---

## 🖥️ UI Features

The app uses an **ultra-futuristic sci-fi dark theme** with:
- **Orbitron** font for headings (Tron-style)
- Cyan/blue neon glow effects and animations
- Circuit board grid background
- Scanning light animations on dividers
- `● ENGINEERED BY DIVYANSH RAJPUT` credit badge (top-right)
- `◉ SYSTEM ONLINE` / `◎ AWAITING KEY` status indicators
- Glowing chat bubbles with slide-in animations
- Source citation cards with relevance scores
- Session metrics panel (turns, avg latency)

---

## 🐳 Docker Deployment

```bash
# Build and start both Streamlit UI + FastAPI
docker compose up --build

# With Redis caching enabled
docker compose --profile cache up --build
```

| Service    | URL                        |
|------------|----------------------------|
| Streamlit  | http://localhost:8501      |
| FastAPI    | http://localhost:8000/docs |
| Redis      | localhost:6379             |

---

## 🔌 FastAPI Reference

### `POST /ingest`
Upload a PDF to the knowledge base.
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@lecture_notes.pdf"
```

### `POST /chat`
Ask a question.
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is gradient descent?"}'
```

### `GET /stats`
Knowledge-base and session statistics.

### `DELETE /reset`
Clear the knowledge base.

---

## ⚙️ Key Design Decisions

### Chunking Strategy
- **RecursiveCharacterTextSplitter** from `langchain-text-splitters` respects paragraph → sentence → word boundaries.
- **Chunk size: 500 chars, overlap: 60 chars** — balances context richness vs. noise.
- Chunks shorter than 80 chars are discarded (headers, page numbers, etc.).

### Embeddings
- **all-MiniLM-L6-v2** — 384-dimensional, fast inference, strong semantic understanding.
- **LRU cache** (256 entries) — avoids re-encoding repeated strings.
- **L2 normalisation** — enables cosine similarity via FAISS inner-product (faster than L2 distance).

### FAISS Index
- **IndexFlatIP** (exact inner-product search) — deterministic, no approximation error.
- Persisted to `embeddings/` folder — survives app restarts.
- Suitable for knowledge bases up to ~100K chunks.

### Retrieval
- **Top-K = 5** retrieved chunks with **score threshold ≥ 0.25**.
- **Jaccard n-gram deduplication** removes near-duplicate chunks before context assembly.
- Fallback: returns top-2 results even below threshold (avoids empty context).

### LLM Integration (Modern LCEL)
- Uses **LangChain Expression Language (LCEL)**: `prompt | llm | StrOutputParser()`
- Replaces deprecated `LLMChain` and `HuggingFaceHub` classes.
- Supports **Groq**, **OpenAI**, and **HuggingFace** interchangeably via `.env`.
- Prompt enforces grounding — model must cite source and page number.

---

## 🛠 Fixed Import Issues (LangChain v0.2+)

If you upgrade LangChain, these imports changed:

| Old (broken) | New (fixed) |
|---|---|
| `from langchain.text_splitter import ...` | `from langchain_text_splitters import ...` |
| `from langchain.prompts import ...` | `from langchain_core.prompts import ...` |
| `from langchain.chains import LLMChain` | Use LCEL: `prompt \| llm \| StrOutputParser()` |
| `from langchain_community.llms import HuggingFaceHub` | `from langchain_huggingface import HuggingFaceEndpoint` |

---

## 💡 Tips for Better Answers

The quality of answers depends on how you ask questions:

| ❌ Vague | ✅ Specific |
|---------|-----------|
| `tell me the topic` | `What topics are covered in Exercise1.pdf?` |
| `explain question 1` | `Explain how to calculate the median from a frequency distribution` |
| `what is this about` | `List all the practice questions in this document` |

**Relevance score guide:**
- 70%+ → Perfect match
- 40–70% → Good match
- 20–40% → Weak — answer may be off
- Below 20% → Very poor match

---

## 📊 Evaluation

```bash
python -m tests.evaluate --eval_file tests/eval_set.json --output results.json
```

| Metric | Description |
|--------|-------------|
| `avg_latency_ms` | Mean wall-clock time per query |
| `p95_latency_ms` | 95th-percentile latency (target: <2000ms) |
| `avg_semantic_sim` | Cosine similarity between question and answer |
| `mean_reciprocal_rank` | How early the relevant source is ranked |
| `avg_keyword_hit_rate` | Fraction of expected keywords in the answer |

---

## 🚀 Scaling to Production

| Concern | Solution |
|---------|----------|
| Large document sets (>100K chunks) | Replace `IndexFlatIP` → `IndexIVFFlat` |
| Slow embedding generation | Switch to `faiss-gpu` + batched encoding |
| High query throughput | FastAPI with multiple Uvicorn workers behind Nginx |
| Repeated query overhead | Add Redis semantic cache |
| Cold start latency | Pre-load FAISS index at container startup |
| Better answer quality | Upgrade to `llama-3.1-70b-versatile` on Groq or GPT-4o |

---

## 🛠 Full Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 |
| UI | Streamlit (custom futuristic CSS) |
| REST API | FastAPI + Uvicorn |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Vector DB | FAISS (faiss-cpu) |
| LLM Orchestration | LangChain LCEL |
| LLM Backends | Groq (Llama3) / OpenAI GPT / HuggingFace |
| PDF Parsing | PyPDF |
| Containerisation | Docker + Docker Compose |
| Caching | In-memory LRU / Redis (optional) |

---

## 👨‍💻 Author

**Divyansh Rajput**
Built with Python, LangChain, FAISS, Sentence-Transformers, Streamlit, and Groq.

---

## 📄 License

MIT — free for academic and commercial use.
