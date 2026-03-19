from typing import List
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model="phi3:mini",
            temperature=0,
        )
    return _llm


def generate_answer(question: str, contexts: List[dict]) -> str:
    context_lines = []

    for i, c in enumerate(contexts, start=1):
        source = c.get("source") or "unknown"
        page = c.get("page")
        page_human = (page + 1) if isinstance(page, int) else None

        cite = f"{source}" + (f", page {page_human}" if page_human else "")
        text = (c.get("content") or "").strip()

        context_lines.append(f"[{i}] ({cite})\n{text}")

    context_block = "\n\n".join(context_lines)

    system = SystemMessage(
        content=(
            "You are a Technical Documentation Assistant.\n"
            "Answer ONLY using the provided documentation excerpts.\n"
            "If the answer is not in the excerpts, say you don't have enough information.\n"
            "Always cite sources like [1], [2]."
        )
    )

    user = HumanMessage(
        content=(
            f"Question:\n{question}\n\n"
            f"Documentation excerpts:\n{context_block}\n\n"
            "Return a concise technical answer with citations."
        )
    )

    llm = _get_llm()
    response = llm.invoke([system, user])
    return response.content