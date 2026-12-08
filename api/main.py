"""FastAPI layer. Pydantic validates every request; all logic lives in core/ (the engine).
Run:  uvicorn api.main:app --reload     then open http://localhost:8000   (Swagger: /docs)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from core.engine import MemoryMesh
from core.models import TRUST
from core import llm

app = FastAPI(title="MemoryMesh", description="Conflict-aware, bi-temporal long-term AI memory")
mesh = MemoryMesh()

class IngestReq(BaseModel):
    source: str; date: str                       # provenance + event time (YYYY-MM-DD)
    text: Optional[str] = None                   # natural language -> LLM/regex extraction
    s: Optional[str] = None; p: str = "runs python"; o: Optional[str] = None   # or an explicit triple
    context: Optional[str] = None; dep: Optional[str] = None; raw: Optional[str] = None

class QueryReq(BaseModel):
    subject: str; predicate: str = "runs python"; at: Optional[str] = None; context: Optional[str] = None

@app.post("/api/ingest")
def ingest(r: IngestReq):
    if r.s and r.o: res = mesh.ingest_triple(r.s, r.p, r.o, r.context or "prod", r.source, r.date, r.raw, r.dep)
    else: res = mesh.ingest_text(r.text or "", r.source, r.date, r.context)
    return {"result": res, **mesh.state()}

@app.post("/api/query")
def query(r: QueryReq): return mesh.query(r.subject, r.predicate, r.at, r.context)

class AskReq(BaseModel):
    question: str; at: Optional[str] = None

@app.post("/api/ask")
def ask(r: AskReq): return mesh.ask(r.question, r.at)

@app.get("/api/state")
def state(): return mesh.state()

@app.post("/api/reset")
def reset(): mesh.reset(); return mesh.state()

class CfgReq(BaseModel):
    key: str = ""

@app.post("/api/config")          # set / clear the Gemini key at runtime (kept in memory only) and test it
def config(c: CfgReq):
    llm.set_key(c.key)
    return llm.test_key() if llm.key() else {"ok": False, "error": "no key set - using rule-based fallback"}

@app.get("/api/status")
def status(): return {**llm.status(), "vector": mesh.vec.kind}

@app.get("/api/sources")
def sources(): return TRUST

@app.get("/")
def home(): return FileResponse(os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html"))
