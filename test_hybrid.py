import json
from hybrid_search import HybridSearcher

def test_basic_search():
    docs = json.load(open("sample_data.json", "r", encoding="utf-8"))
    hs = HybridSearcher(docs)
    out = hs.search("cloud migration", k=3, alpha=0.5)
    assert len(out) == 3
    assert all("score" in r for r in out)
    assert any("Cloud Migration" in r["title"] for r in out)
