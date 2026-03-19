import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from app.services.retrieval import retrieve_context
from app.services.llm import generate_answer


app = FastAPI(title="AI Knowledge Assistant")


# ---------- Models ----------
class AskRequest(BaseModel):
    question: str
    top_k: int = 3


class ContextChunk(BaseModel):
    content: str
    source: Optional[str] = None
    page: Optional[int] = None  # PyPDFLoader geralmente usa page 0-based


class AskResponse(BaseModel):
    question: str
    answer: str
    contexts: List[ContextChunk]
    metrics: dict


# ---------- Routes ----------
@app.get("/")
def root():
    return {
        "message": "AI Knowledge Assistant is running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    start_total = time.perf_counter()

    # ---------- 1) Retrieval ----------
    try:
        start_retrieval = time.perf_counter()
        docs = retrieve_context(
            question=request.question,
            k=request.top_k
        )
        retrieval_time = time.perf_counter() - start_retrieval
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval error: {str(e)}"
        )

    contexts: List[ContextChunk] = [
        ContextChunk(
            content=doc.page_content,
            source=(doc.metadata or {}).get("source"),
            page=(doc.metadata or {}).get("page"),
        )
        for doc in docs
    ]

    # ---------- 2) LLM ----------
    try:
        contexts_dicts = []
        for c in contexts:
            if hasattr(c, "model_dump"):  # pydantic v2
                contexts_dicts.append(c.model_dump())
            else:  # pydantic v1
                contexts_dicts.append(c.dict())

        start_llm = time.perf_counter()
        answer = generate_answer(
            question=request.question,
            contexts=contexts_dicts
        )
        llm_time = time.perf_counter() - start_llm

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=(
                "LLM error (Ollama). "
                "Check if Ollama is running and the model is available. "
                f"Details: {str(e)}"
            )
        )

    total_time = time.perf_counter() - start_total

    # ---------- 3) Response ----------
    return AskResponse(
        question=request.question,
        answer=answer,
        contexts=contexts,
        metrics={
            "latency_total_ms": round(total_time * 1000, 2),
            "retrieval_ms": round(retrieval_time * 1000, 2),
            "llm_ms": round(llm_time * 1000, 2),
            "top_k_requested": request.top_k,
            "contexts_returned": len(contexts),
        }
    )
