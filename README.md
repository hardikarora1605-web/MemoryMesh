# 🧠 MemoryMesh: Conflict-Aware Long-Term AI Memory
 
> AI memory that knows what is true **now**, what used to be true, **who said it**, and **what breaks** when something changes.
 
Most AI memory systems follow *store → retrieve → generate*. That fails in the real world, where information becomes outdated, contradictory, context-dependent and partially reliable. MemoryMesh treats memory as a **version-controlled, bi-temporal state machine** instead of a text dump.
 
## The problem
 
Embedding similarity cannot tell a contradiction from a duplicate:
 
```
"Server A uses Python 3.10"   vs   "Server A uses Python 3.12"   →   very high similarity
```
 
A standard RAG pipeline retrieves both and the agent guesses. MemoryMesh decides, for every new fact, whether to **replace, refine, coexist with, or reject** what it already knows.
 
## Features
 
| Capability | How it works |
|---|---|
| **Four-way conflict resolution** | `SUPERSEDE`, `COEXIST`, `REFINE` or `DISPUTED` verdict for every incoming fact |
| **Bi-temporal memory** | `valid_from` / `valid_to` (real-world time) plus `recorded_at` (when the system learned it) |
| **Time travel** | Slider and `at=` parameter replay what the memory believed on any past date |
| **Provenance and trust** | Each source has a trust weight; low-trust claims cannot overwrite high-trust facts |
| **Context isolation** | Two "contradictory" facts can both be true in different contexts (prod vs staging) |
| **Dependency ripple** | Changing a fact flags dependent facts as `AT_RISK`, up to 2 hops |
| **Confidence decay** | Volatile facts (such as server config) lose confidence over time |
| **Free-form questions** | Ask in plain language; answers are grounded in the verified subgraph |
| **RAG comparison** | A side-by-side naive-similarity baseline over the same data |
 
## How it works
 
```
 raw text ─► 1 Extract ─► 2 Retrieve ─► 3 Classify ─► 4 Mutate ─► 5 Ripple
             (triple)     entity graph   LLM / rules   graph +      DEPENDS_ON
                          + vector       → policy      timestamps   → AT_RISK
```
 
1. **Extract**: a sentence becomes a structured fact `(subject, predicate, object)` with context, source and date.
2. **Retrieve (hybrid)**: union of an exact entity lookup in the graph and a semantic top-k from the vector index.
3. **Classify**: the LLM (or built-in rules) labels the relation as `SAME`, `REFINES`, `CONTRADICTS`, `DIFFERENT_SCOPE` or `UNRELATED`. A deterministic policy then picks the verdict.
4. **Mutate**: plain Python applies the change: closes `valid_to`, sets statuses, adds edges.
5. **Ripple**: a graph walk flags downstream memories as `AT_RISK`.
 
**Design rule:** the LLM only *labels*. Trust gaps, timestamps and every graph change are deterministic, testable code.
 
### Verdict policy
 
| Situation | Verdict |
|---|---|
| Same scope, different value, newer date, trust gap ≤ 0.20 | `SUPERSEDE` |
| Same scope, new source's trust is more than 0.20 below the existing one | `DISPUTED` |
| Same scope, claim older than the current fact | `DISPUTED` |
| Same scope, same date, trust within 0.10 of each other | both `DISPUTED` (human review) |
| Different context | `COEXIST` |
| Same value again, or added detail (`3.12` → `3.12.4`) | `REFINE` |
 
### Status colors in the UI
 
🟢 `ACTIVE` · ⚪ `HISTORICAL` (dashed) · 🔴 `DISPUTED` · 🟠 `AT_RISK` (pulsing)
 
## Tech stack
 
- **Backend:** Python, FastAPI, Pydantic
- **Graph:** NetworkX (swappable to Neo4j)
- **Vector search:** ChromaDB, with a built-in bag-of-words fallback if Chroma is unavailable (swappable to Qdrant)
- **LLM (optional):** Google Gemini with structured JSON output; deterministic rule-based fallback otherwise
- **Frontend:** single-page HTML/CSS/JS, no build step
 
## Quick start
 
```bash
git clone https://github.com/<your-username>/memorymesh.git
cd memorymesh
pip install -r requirements.txt
uvicorn api.main:app --reload
```
 
Open **http://localhost:8000** (API docs at **/docs**).
 
> The first run with ChromaDB downloads a small embedding model (about 80 MB). Do one full run before a live demo so it is cached.
 
### Optional: enable Gemini
 
Create an API key in [Google AI Studio](https://aistudio.google.com), then:
 
```bash
cp .env.example .env        # Windows: copy .env.example .env
```
 
```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.8-flash
```
 
Restart the server. The pill at the top right shows the active LLM. You can also paste a key in the UI (kept in server memory only). **Never commit `.env`.**
 
Without a key the app works fully using rule-based extraction. Rules understand simple "subject verb object" sentences; Gemini handles arbitrary phrasing.
 
## Demo scenario
 
Press **▶ Run all** in the UI, or click the five steps yourself:
 
1. `Server A runs Python 3.10.` → new active fact
2. `Billing Service depends on Python 3.10 on Server A.` → linked by a dependency edge
3. `Server A migrated to Python 3.12.` (CI/CD, trust 0.95) → **SUPERSEDE**; Billing becomes `AT_RISK`
4. `Server A still uses Python 3.10 in the Staging environment.` → **COEXIST**
5. `Pretty sure Server A was downgraded back to Python 3.8.` (Intern Slack, trust 0.40) → **DISPUTED**
 
Then ask *"What Python version does Server A run?"* (3.12 prod, 3.10 staging, rumor ignored, Billing flagged) and drag the slider back to February (3.10).
 
## API
 
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/ingest` | Add a fact (natural-language `text`, or explicit `s`, `p`, `o`) with `source`, `date`, `context` |
| `POST` | `/api/ask` | Free-text question, optionally at a past date (`at`) |
| `POST` | `/api/query` | Structured query by subject and predicate |
| `GET` | `/api/state` | Full graph: nodes, edges, log |
| `POST` | `/api/reset` | Clear memory |
| `GET` | `/api/sources` | Source trust table |
| `GET` / `POST` | `/api/status`, `/api/config` | LLM and vector status; set and test a Gemini key |
 
Example:
 
```bash
curl -X POST localhost:8000/api/ingest -H "Content-Type: application/json" \
  -d '{"text":"Server A migrated to Python 3.12.","source":"CI/CD Pipeline","date":"2026-03-01"}'
```
 
## Project structure
 
```
memorymesh/
├── api/main.py        # FastAPI app + Pydantic request models
├── core/
│   ├── engine.py      # 5-stage pipeline, verdict policy, ripple, time travel, ask()
│   ├── llm.py         # Gemini boundary (extract / classify / phrase) + rule fallback
│   ├── models.py      # Node data model, source trust table
│   └── vector.py      # ChromaDB index with fallback
├── frontend/index.html
├── tests/test_core.py
├── requirements.txt
└── .env.example
```
 
## Tests
 
```bash
python tests/test_core.py
```
 
Covers the full conflict scenario, time travel, equal-trust disputes, refinement, 2-hop ripple and free-text questions. The core engine needs only `networkx`.
 
## Scalability
 
- **Candidate narrowing:** a new memory is never compared against the whole store. Entity indexing plus vector search return a handful of candidates before any model call (sublinear, not a full scan).
- **Tiered models:** routine checks can use a cheap or local classifier, with a stronger model reserved for high-stakes disputes.
- **Storage swap:** the graph and vector layers sit behind small interfaces so NetworkX → Neo4j and Chroma → Qdrant are drop-in changes.
 
## Limitations and roadmap
 
- Trust weights are hand-set; production would learn or configure them per organization.
- Rule-based extraction covers simple sentences only; use Gemini for open-domain text.
- State is in memory (resets on restart); persistence is a planned addition.
- Planned: a labeled conflict benchmark against standard RAG, persistent storage, multi-hop reasoning over dependency types, and a human-review queue for `DISPUTED` items.
 
## License
 
[MIT](LICENSE): add a `LICENSE` file before publishing, or choose your own.
 
## Team
 
`[Team name]` · `[Member names]` · Built for `[Hackathon name]`
 
