from pathlib import Path
from typing import List

import streamlit as st

from indexer import build_index
from retriever import TicketRetriever
from ticket_workflow import (
    build_similarity_query,
    create_ticket_from_user_input,
    filter_similar_instances,
)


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
    min_match_score = st.sidebar.slider("Similarity threshold", min_value=0.0, max_value=1.0, value=0.08, step=0.01)
    index_path = Path(".rag_index")
    ticket_details_path = Path("data/ticket_details.csv")
    resolution_notes_path = Path("data/ticket_resolution_notes.csv")

    if st.button("Build / Rebuild Index"):
        with st.spinner("Building TF-IDF index..."):
            build_index(
                ticket_csv=ticket_details_path,
                notes_csv=resolution_notes_path,
                output_dir=index_path,
            )
        st.success("Index built successfully.")

    retriever = get_retriever(index_path)
    if retriever is None:
        st.info("No index found yet. Click 'Build / Rebuild Index' first.")
        return

    st.subheader("Create Ticket (Live Duplicate Check First)")
    st.caption(
        "As you type title/description, this automatically checks similar existing tickets before creation."
    )

    new_title = st.text_input("New Ticket Title", key="new_ticket_title")
    new_description = st.text_area("New Ticket Description", key="new_ticket_description", height=120)
    new_notes = st.text_area("New Ticket Notes", key="new_ticket_notes", height=100)
    has_duplicate_query = bool(new_title.strip() or new_description.strip())
    live_matches = []

    if has_duplicate_query:
        similar_query = build_similarity_query(new_title, new_description, new_notes)
        raw_matches = retriever.search(similar_query, top_k=top_k)
        live_matches = filter_similar_instances(raw_matches, min_match_score)
        if live_matches:
            st.warning(f"Found {len(live_matches)} similar ticket(s). Review before creating.")
            for i, item in enumerate(live_matches, start=1):
                notes_fields = item.get("notes_fields", {})
                with st.expander(
                    f"{i}. OrderID {item['order_id']} (score={item['score']:.4f})",
                    expanded=(i == 1),
                ):
                    st.write(f"Status: {notes_fields.get('Status', '')}")
                    st.write(f"Subject: {notes_fields.get('OtherSubject', '')}")
                    st.write(f"Description: {notes_fields.get('Description', '')}")
                    st.write(f"Resolution Notes: {notes_fields.get('TicketResolutionNotes', '')}")
        else:
            st.success("No similar tickets found above threshold.")
    else:
        st.info("Start typing title/description to run duplicate ticket suggestions.")

    st.markdown("Type `create ticket` exactly to create. Any other input exits without creating.")
    decision = st.text_input("Decision", key="new_ticket_decision")
    if st.button("Create Ticket"):
        if not (new_title.strip() and new_description.strip()):
            st.warning("Title and description are required.")
        elif decision.strip().lower() == "create ticket":
            created = create_ticket_from_user_input(
                title=new_title,
                description=new_description,
                notes=new_notes,
                ticket_details_csv=ticket_details_path,
                resolution_notes_csv=resolution_notes_path,
            )
            build_index(
                ticket_csv=ticket_details_path,
                notes_csv=resolution_notes_path,
                output_dir=index_path,
            )
            st.success(
                f"Ticket created: OrderID {created['order_id']} | "
                f"IT Ticket {created['it_support_ticket']}."
            )
            st.session_state["new_ticket_decision"] = ""
        else:
            st.info("Exited without creating a ticket.")

    st.divider()
    query = st.text_input("Ask about tickets, issues, compensation, or status")
    if query:
        results = retriever.search(query, top_k=top_k)
        st.subheader("Retrieved Results")
        for i, result in enumerate(results, start=1):
            with st.expander(
                f"{i}. OrderID {result['order_id']} (score={result['score']:.4f})",
                expanded=(i == 1),
            ):
                st.text(result["document"])

        if st.checkbox("Generate grounded answer with LLM"):
            contexts = [r["document"] for r in results]
            with st.spinner("Generating answer..."):
                answer = llm_answer(query, contexts)
            st.subheader("LLM Answer")
            st.write(answer)


if __name__ == "__main__":
    main()
