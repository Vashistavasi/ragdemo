from pathlib import Path
from typing import List

import streamlit as st

from indexer import build_index
from retriever import TicketRetriever


def llm_answer(query: str, contexts: List[str]) -> str:
    try:
        from openai import OpenAI
    except ImportError:
        return "OpenAI package is not installed. Run `pip install openai`."

    api_key = st.secrets.get("OPENAI_API_KEY") or st.session_state.get("openai_api_key") or ""
    if not api_key:
        return "No OpenAI API key set. Add it in Streamlit secrets or sidebar input."

    client = OpenAI(api_key=api_key)
    context_block = "\n\n---\n\n".join(contexts)
    prompt = (
        "You are a telecom support analyst. Use ONLY the provided context.\n"
        "If context is insufficient, say so explicitly.\n\n"
        f"Question: {query}\n\nContext:\n{context_block}"
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content or "No response."


def get_retriever(index_path: Path) -> TicketRetriever | None:
    if not (index_path / "index.json").exists():
        return None
    return TicketRetriever(index_path)


def main() -> None:
    st.set_page_config(page_title="AT&T Sales Support RAG", page_icon=":telephone_receiver:")
    st.title("AT&T Sales Support RAG")
    st.caption("Index, retrieve, and optionally synthesize answers from ticket + resolution data.")

    st.sidebar.header("Settings")
    st.sidebar.text_input("OpenAI API Key (optional)", key="openai_api_key", type="password")
    top_k = st.sidebar.slider("Top K results", min_value=1, max_value=10, value=3)
    index_path = Path(".rag_index")

    if st.button("Build / Rebuild Index"):
        with st.spinner("Building TF-IDF index..."):
            build_index(
                ticket_csv=Path("data/ticket_details.csv"),
                notes_csv=Path("data/ticket_resolution_notes.csv"),
                output_dir=index_path,
            )
        st.success("Index built successfully.")

    retriever = get_retriever(index_path)
    if retriever is None:
        st.info("No index found yet. Click 'Build / Rebuild Index' first.")
        return

    query = st.text_input("Ask about tickets, issues, compensation, or status")
    if not query:
        return

    results = retriever.search(query, top_k=top_k)
    st.subheader("Retrieved Results")
    for i, result in enumerate(results, start=1):
        with st.expander(f"{i}. OrderID {result['order_id']} (score={result['score']:.4f})", expanded=(i == 1)):
            st.text(result["document"])

    if st.checkbox("Generate grounded answer with LLM"):
        contexts = [r["document"] for r in results]
        with st.spinner("Generating answer..."):
            answer = llm_answer(query, contexts)
        st.subheader("LLM Answer")
        st.write(answer)


if __name__ == "__main__":
    main()
