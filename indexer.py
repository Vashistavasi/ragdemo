import argparse
import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
from typing import Dict, List

ARTIFACTS_DIR = Path(".rag_index")
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [{k: (v or "").strip() for k, v in row.items()} for row in reader]


def build_document(ticket_row: Dict[str, str], note_row: Dict[str, str]) -> str:
    sections: List[str] = [f"OrderID: {ticket_row.get('OrderID', '')}", "", "Ticket Details:"]
    for k, v in ticket_row.items():
        if k == "OrderID":
            continue
        sections.append(f"- {k}: {v}")

    sections.extend(["", "Ticket Resolution Notes:"])
    for k, v in note_row.items():
        if k == "OrderID":
            continue
        sections.append(f"- {k}: {v}")

    return "\n".join(sections)


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def build_index(
    ticket_csv: Path,
    notes_csv: Path,
    output_dir: Path,
) -> None:
    ticket_rows = read_csv_rows(ticket_csv)
    note_rows = read_csv_rows(notes_csv)
    notes_by_order = {row["OrderID"]: row for row in note_rows if row.get("OrderID")}

    records = []
    for ticket in ticket_rows:
        order_id = ticket.get("OrderID", "")
        if not order_id:
            continue
        note = notes_by_order.get(order_id, {"OrderID": order_id})
        doc_text = build_document(ticket, note)
        records.append(
            {
                "order_id": order_id,
                "document": doc_text,
                "ticket_fields": ticket,
                "notes_fields": note,
            }
        )

    if not records:
        raise RuntimeError("No records found to index. Verify CSV files contain data.")

    document_terms: List[Counter[str]] = []
    doc_freq: Counter[str] = Counter()
    for record in records:
        tokens = tokenize(record["document"])
        tf = Counter(tokens)
        document_terms.append(tf)
        doc_freq.update(tf.keys())

    num_docs = len(records)
    idf: Dict[str, float] = {
        term: math.log((num_docs + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()
    }

    doc_vectors: List[Dict[str, float]] = []
    for tf in document_terms:
        weights = {term: (1.0 + math.log(count)) * idf[term] for term, count in tf.items() if count > 0}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        doc_vectors.append({term: w / norm for term, w in weights.items()})

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "documents.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )
    (output_dir / "index.json").write_text(
        json.dumps(
            {
                "retrieval_backend": "tfidf_sparse_cosine",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "num_documents": len(records),
                "tickets_csv": str(ticket_csv),
                "notes_csv": str(notes_csv),
                "idf": idf,
                "doc_vectors": doc_vectors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Indexed {len(records)} records into {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local RAG index for AT&T support data.")
    parser.add_argument("--tickets", default="data/ticket_details.csv", type=Path)
    parser.add_argument("--notes", default="data/ticket_resolution_notes.csv", type=Path)
    parser.add_argument("--out", default=ARTIFACTS_DIR, type=Path)
    args = parser.parse_args()

    build_index(args.tickets, args.notes, args.out)


if __name__ == "__main__":
    main()
