# MemoryMesh - conflict-aware, bi-temporal AI memory
Run:  pip install -r requirements.txt && uvicorn api.main:app --reload   -> http://localhost:8000
Test: python tests/test_core.py   (core engine needs only networkx)
Optional: export GEMINI_API_KEY=...  (LLM extraction + relation labels; rules are used otherwise)

Pipeline (core/engine.py): 1 extract triple -> 2 hybrid retrieval (entity graph + vector) ->
3 LLM/rule relation + deterministic trust/time policy -> 4 graph mutation -> 5 2-hop AT_RISK ripple.
Verdicts: NEW, SUPERSEDE, COEXIST, REFINE, DISPUTED.  Swap path: NetworkX->Neo4j, Chroma->Qdrant (VectorIndex/engine are the only seams).
