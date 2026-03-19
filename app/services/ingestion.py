from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 🔹 Descobre a raiz do projeto automaticamente
BASE_DIR = Path(__file__).resolve().parents[2]

# 🔹 Carrega .env (opcional agora, mas mantemos padrão)
load_dotenv(BASE_DIR / ".env")

# 🔹 Paths absolutos
DATA_PATH = BASE_DIR / "data" / "raw"
VECTOR_STORE_PATH = BASE_DIR / "vector_store"


def run_ingestion():
    print(f"📁 BASE_DIR: {BASE_DIR}")
    print(f"📁 DATA_PATH: {DATA_PATH}")

    # Garante que a pasta existe
    DATA_PATH.mkdir(parents=True, exist_ok=True)

    docs = []

    for file in DATA_PATH.iterdir():
        if file.is_file() and file.suffix.lower() == ".txt":
            docs.extend(TextLoader(file, encoding="utf-8").load())

        elif file.is_file() and file.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(file)).load())

    if not docs:
        raise RuntimeError(
            "Nenhum arquivo .txt ou .pdf encontrado em data/raw.\n"
            "👉 Coloque pelo menos um PDF ou TXT para ingestão."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    # ✅ EMBEDDINGS LOCAIS (SEM OPENAI)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(str(VECTOR_STORE_PATH))

    print("✅ Ingestão concluída com sucesso (PDF/TXT + embeddings locais)")
    print(f"📦 Vector store salvo em: {VECTOR_STORE_PATH}")


if __name__ == "__main__":
    run_ingestion()