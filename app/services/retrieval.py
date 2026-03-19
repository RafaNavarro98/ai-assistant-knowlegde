from pathlib import Path
from typing import List, Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# 🔹 Raiz do projeto
BASE_DIR = Path(__file__).resolve().parents[2]
VECTOR_STORE_PATH = BASE_DIR / "vector_store"

# 🔹 Embeddings (ok manter global)
_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

_db: Optional[FAISS] = None


def _get_db() -> FAISS:
    """Carrega o FAISS só quando necessário (evita derrubar o FastAPI no startup)."""
    global _db

    if _db is None:
        if not VECTOR_STORE_PATH.exists():
            raise FileNotFoundError(
                f"Vector store não encontrado em: {VECTOR_STORE_PATH}\n"
                f"👉 Rode: python -m app.services.ingestion"
            )

        _db = FAISS.load_local(
            str(VECTOR_STORE_PATH),
            _embeddings,
            allow_dangerous_deserialization=True
        )

    return _db


def retrieve_context(question: str, k: int = 3) -> List[Document]:
    db = _get_db()
    return db.similarity_search(question, k=k)