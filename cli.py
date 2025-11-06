import argparse, json
from hybrid_search import HybridSearcher

def main():
    parser = argparse.ArgumentParser(description="Hybrid AI Search (semantic × keyword)")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--k", type=int, default=5, help="Number of results")
    parser.add_argument("--alpha", type=float, default=0.5, help="Semantic weight 0..1")
    parser.add_argument("--data", default="sample_data.json", help="Path to JSON documents")
    args = parser.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        docs = json.load(f)

    searcher = HybridSearcher(docs)
    results = searcher.search(args.query, k=args.k, alpha=args.alpha)

    for i, r in enumerate(results, 1):
        print(f"{i:2d}. [{r['score']:.3f}] {r['title']}  (bm25={r['bm25']:.3f}, sem={r['semantic']:.3f})")
        print(f"    tags: {', '.join(r['tags']) if r['tags'] else '-'}")
        print(f"    {r['snippet']}")
        print()

if __name__ == "__main__":
    main()
