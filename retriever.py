import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


class TicketRetriever:
    def __init__(self, index_dir: Path = Path(".rag_index")) -> None:
        self.index_dir = index_dir
        self.documents = json.loads((index_dir / "documents.json").read_text(encoding="utf-8"))
        self.metadata = json.loads((index_dir / "index.json").read_text(encoding="utf-8"))
        self.idf: Dict[str, float] = self.metadata["idf"]
        self.doc_vectors: List[Dict[str, float]] = self.metadata["doc_vectors"]

    def _query_vector(self, query: str) -> Dict[str, float]:
        tokens = TOKEN_PATTERN.findall(query.lower())
        tf = Counter(tokens)
        if not tf:
            return {}

        # Terms missing from training index are ignored to keep scores stable.
        weights = {}
        for term, count in tf.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            weights[term] = (1.0 + math.log(count)) * idf

        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        return {term: w / norm for term, w in weights.items()}

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        query_vector = self._query_vector(query)
        if not query_vector:
            return []

        scored = []
        for idx, doc_vector in enumerate(self.doc_vectors):
            score = sum(weight * doc_vector.get(term, 0.0) for term, weight in query_vector.items())
            scored.append((idx, score))

        score_by_idx = dict(scored)
        top_indices = [idx for idx, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]]
        results = []
        for idx in top_indices:
            doc = self.documents[int(idx)]
            results.append(
                {
                    "order_id": doc["order_id"],
                    "score": float(score_by_idx[idx]),
                    "document": doc["document"],
                    "ticket_fields": doc["ticket_fields"],
                    "notes_fields": doc["notes_fields"],
                }
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve top ticket matches from local index.")
    parser.add_argument("--query", required=True, help="Search query")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--index-dir", default=".rag_index", type=Path)
    args = parser.parse_args()

    retriever = TicketRetriever(index_dir=args.index_dir)
    results = retriever.search(args.query, top_k=args.top_k)

    for i, item in enumerate(results, start=1):
        print(f"\n{i}. OrderID={item['order_id']}  Score={item['score']:.4f}")
        notes = item["notes_fields"].get("TicketResolutionNotes", "")
        if notes:
            print(f"   TicketResolutionNotes: {notes}")


if __name__ == "__main__":
    main()
