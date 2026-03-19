import os
import requests
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")
APP_TITLE = os.getenv("APP_TITLE", "AI Knowledge Assistant")

# Page config
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📘",
    layout="wide"
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")

    top_k = st.slider(
        "Number of context chunks",
        min_value=1,
        max_value=10,
        value=5
    )

    st.markdown("---")
    st.caption(
        "Backend: FastAPI + FAISS\n\n"
        "LLM: Local (Ollama)\n\n"
        "Purpose: Technical documentation assistant"
    )

# ---------- Main ----------
st.title("📘 " + APP_TITLE)
st.caption("Ask questions about your technical documentation")

question = st.text_area(
    "Your question",
    placeholder="e.g. What technologies are used in this solution?",
    height=120
)

ask_clicked = st.button("Ask")

if ask_clicked:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    API_URL,
                    json={
                        "question": question,
                        "top_k": top_k
                    },
                    timeout=400
                )
            except Exception as e:
                st.error(f"Failed to connect to backend: {e}")
                st.stop()

        if response.status_code != 200:
            st.error(response.text)
        else:
            data = response.json()

            st.subheader("✅ Answer")
            st.write(data.get("answer", ""))

            st.markdown("---")
            st.subheader("📚 Sources")

            for i, ctx in enumerate(data.get("contexts", []), start=1):
                source = ctx.get("source", "unknown")
                page = ctx.get("page")
                page_display = page + 1 if isinstance(page, int) else "?"

                with st.expander(f"[{i}] {source} — page {page_display}"):
                    st.write(ctx.get("content", ""))
