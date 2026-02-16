# AT&T Sales Support RAG

This project includes:

- `data/ticket_details.csv`: ticket/order details with all requested business fields.
- `data/ticket_resolution_notes.csv`: ticket resolution notes keyed by `OrderID`.
- `indexer.py`: builds a local TF-IDF vector index from both files.
- `retriever.py`: retrieves top matching records for a query with cosine similarity.
- `app.py`: Streamlit UI for retrieval + optional LLM answer generation.

## Notes

- `OrderID` is the join key between both files.
- Your input field list included `data_load_id` twice. The dataset uses one `data_load_id` and one `data_load_id_date`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core CLI indexing/retrieval (`indexer.py`, `retriever.py`) uses only Python standard library.
`streamlit` and `openai` are only needed for the UI and optional answer synthesis.

## Build Index

```bash
python indexer.py \
  --tickets data/ticket_details.csv \
  --notes data/ticket_resolution_notes.csv \
  --out .rag_index
```

## Retrieve from CLI

```bash
python retriever.py --query "Which orders had compensation due to carrier delays?" --top-k 3
```

## Run Streamlit App

```bash
streamlit run app.py
```

In the app:

1. Click **Build / Rebuild Index**.
2. Enter your query.
3. Optionally provide an OpenAI API key and enable LLM answer synthesis.

## New Ticket Creation Guard (Live RAG Suggestions First)

The app places ticket creation at the top and enforces this workflow in **Create Ticket (Live Duplicate Check First)**:

1. Start typing **title** and **description** (and optional notes).
2. Similar existing tickets are checked and displayed automatically while typing.
3. Type `create ticket` exactly and click **Create Ticket**.

Behavior:

- If decision is exactly `create ticket`, the app creates a new ticket row in:
  - `data/ticket_details.csv`
  - `data/ticket_resolution_notes.csv`
- Any other decision exits without creating a ticket.
