# AI Knowledge Assistant (RAG with Local LLM)

A **Retrieval-Augmented Generation (RAG)** system designed to query technical documentation using a **local Large Language Model (LLM)**.  
Built with **FastAPI**, **FAISS**, **LangChain**, **Ollama**, and a lightweight **Streamlit UI**, this project demonstrates an end-to-end AI application with real performance metrics and no dependency on paid APIs.

---

## 🚀 Key Features

- **RAG Pipeline**: Semantic retrieval with FAISS + grounded LLM responses
- **Local LLM (Ollama)**: Fully offline execution (no OpenAI / Azure costs)
- **FastAPI Backend**: Clean and modular REST API
- **Streamlit Frontend**: Simple UI for demos and experimentation

User (Streamlit UI)
↓
FastAPI (/ask)
↓
FAISS Vector Search (semantic retrieval)
↓
Context-aware Prompt Construction
↓
Local LLM via Ollama
↓
Answer + Sources + Metrics


---

## 🛠️ Tech Stack

**Backend**
- Python 3.10+
- FastAPI
- LangChain
- FAISS
- Ollama (local LLM runtime)

**Frontend**
- Streamlit

**Models**
- Default: `phi3:mini` (fast, lightweight)
- Optional: `llama3.1:8b` (higher quality, slower)

---

## 📊 Performance Metrics (Local Machine)

Baseline configuration:
- Model: `phi3:mini`
- `top_k = 3`

Typical results:

| Metric            | Value (approx.) |
|------------------|-----------------|
| Retrieval Time   | ~50–120 ms      |
| LLM Generation   | ~1–5 s          |
| Total Latency    | ~2–6 s          |

Metrics are computed in the backend and returned with every response.

---


## 📐 Architecture & Project Structure

The project follows a clear separation of concerns between **API**, **data ingestion**, **vector storage**, and **user interface**, making it easy to understand, maintain, and extend.

## 📂 Project Structure
```text
AI-ASSISTANT-KNOWLEDGE/
├── app/
│   ├── main.py              # FastAPI entrypoint (REST API)
│   └── services/
│       ├── retrieval.py     # FAISS-based semantic retrieval
│       └── llm.py           # Local LLM wrapper (Ollama)
│
├── data/                    # Source documents (PDFs, docs, etc.)
│
├── vector_store/            # FAISS index persisted on disk
│
├── ui/
│   └── app.py               # Streamlit frontend
│
├── .env                     # Environment variables
├── requirements.txt
└── README.md

### Component Responsibilities

- **`app/`**  
  Contains the FastAPI backend responsible for handling user requests, orchestrating retrieval, and generating answers using the LLM.

- **`services/retrieval.py`**  
  Handles semantic search using FAISS. It loads the vector index and retrieves the most relevant document chunks based on the user query.

- **`services/llm.py`**  
  Wraps the local LLM (via Ollama) and generates grounded responses using only the retrieved context.

- **`data/`**  
  Stores the original documentation used for ingestion (e.g. PDFs).

- **`vector_store/`**  
  Persists the FAISS vector index generated during ingestion, enabling fast semantic search.

- **`ui/`**  
  Contains the Streamlit application used to interact with the assistant, display answers, sources, and performance metrics.

This structure reflects a **production-oriented RAG architecture**, with clear boundaries between ingestion, retrieval, generation, and presentation layers.

---

## ▶️ Running the Project Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt

2. Start Ollama and pull a model
ollama pull phi3:mini

3. Start the backend
uvicorn app.main:app --reload

Verify:

http://127.0.0.1:8000/health
http://127.0.0.1:8000/docs

4. Start the frontend
streamlit run ui/app.py

Open:

http://localhost:8501

API Example
POST /ask
{
  "question": "What technologies are used in this solution?",
  "top_k": 3
}

Response (simplified)
{
  "answer": "...",
  "contexts": [...],
  "metrics": {
    "latency_total_ms": 3820,
    "retrieval_ms": 85,
    "llm_ms": 3735
  }
}

Design Decisions

Local LLM: avoids cost, enables offline usage, and highlights performance trade-offs
Streamlit UI: fast iteration and demo-focused, no frontend overengineering
Metrics-first approach: latency and bottlenecks are explicit
Clear separation of concerns: backend logic is decoupled from UI

Possible Extensions:

Streaming responses
Model benchmarking (phi3 vs llama)
Dockerization
Caching layer
Authentication / multi-user support

Author
Rafael Navarro Costa e Silva