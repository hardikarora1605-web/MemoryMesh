import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.engine import MemoryMesh
SC = [("Server A runs Python 3.10.", "DevOps Docs", "2026-01-10"),
      ("Billing Service depends on Python 3.10 on Server A.", "DevOps Docs", "2026-01-12"),
      ("Server A migrated to Python 3.12.", "CI/CD Pipeline", "2026-03-01"),
      ("Server A still uses Python 3.10 in the Staging environment.", "QA Lead", "2026-03-02"),
      ("Pretty sure Server A was downgraded back to Python 3.8.", "Intern Slack", "2026-03-03")]

def test_demo():
    m = MemoryMesh(); v = [m.ingest_text(t, s, d)["verdict"] for t, s, d in SC]
    assert v == ["NEW", "NEW", "SUPERSEDE", "COEXIST", "DISPUTED"], v
    st = {n.id: n.status for n in m.N.values()}
    assert st == {"m1": "HISTORICAL", "m2": "AT_RISK", "m3": "ACTIVE", "m4": "ACTIVE", "m5": "DISPUTED"}, st
    q = m.query("Server A")
    assert sorted(a["value"] + a["ctx"] for a in q["memorymesh"]["answer"]) == ["3.10staging", "3.12prod"]
    assert q["memorymesh"]["warnings"] and "3.8" in q["memorymesh"]["ignored"][0]
    assert q["rag"]["answer"].startswith("Conflicting")
    assert [a["value"] for a in m.query("Server A", at="2026-02-15")["memorymesh"]["answer"]] == ["3.10"]  # time travel
    assert m.query("Billing Service", "requires python", at="2026-02-15")["memorymesh"]["warnings"] == []   # not yet at risk

def test_equal_trust_and_refine_and_2hop():
    m = MemoryMesh()
    m.ingest_triple("S", "runs python", "3.10", "prod", "DevOps Docs", "2026-03-01")
    assert m.ingest_triple("S", "runs python", "3.12", "prod", "DevOps Docs", "2026-03-01")["verdict"] == "DISPUTED"
    assert {n.status for n in m.N.values()} == {"DISPUTED"}
    m = MemoryMesh()
    m.ingest_triple("A", "runs python", "3.10", "prod", "DevOps Docs", "2026-01-01")
    assert m.ingest_triple("A", "runs python", "3.10.4", "prod", "QA Lead", "2026-01-02")["verdict"] == "REFINE"
    m.ingest_triple("B", "requires python", "3.10", "prod", "DevOps Docs", "2026-01-03", dep="A|runs python")
    m.ingest_triple("C", "requires python", "3.10", "prod", "DevOps Docs", "2026-01-04", dep="B|requires python")
    r = m.ingest_triple("A", "runs python", "3.12", "prod", "CI/CD Pipeline", "2026-02-01")
    assert r["verdict"] == "SUPERSEDE" and len(r["flagged"]) == 2   # 2-hop cascade

if __name__ == "__main__":
    test_demo(); test_equal_trust_and_refine_and_2hop(); print("ALL TESTS PASSED")


def test_free_text():
    m = MemoryMesh()
    m.ingest_text("Alice lives in Paris.", "Slack Chat", "2026-01-01")
    assert m.ingest_text("Alice moved to Berlin.", "Senior Engineer", "2026-02-01")["verdict"] == "SUPERSEDE"
    a = m.ask("Where does Alice live?")
    assert a["parsed"]["s"] == "Alice" and a["memorymesh"]["groups"][0]["current"][0]["value"] == "Berlin"
    assert m.ask("Where does Alice live?", at="2026-01-15")["memorymesh"]["groups"][0]["current"][0]["value"] == "Paris"
    m = MemoryMesh()
    for t, s, d in SC: m.ingest_text(t, s, d)
    a = m.ask("What Python version does Server A run?")["memorymesh"]
    assert sorted(c["value"] for c in a["groups"][0]["current"]) == ["3.10", "3.12"] and a["warnings"]
    assert m.ask("what about the weather?")["memorymesh"]["groups"] == []

if __name__ == "__main__":
    test_free_text(); print("FREE-TEXT TESTS PASSED")
