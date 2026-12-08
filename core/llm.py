"""LLM boundary. The LLM may ONLY (1) extract a triple and (2) label the semantic
relation of new-vs-candidate. It never mutates memory. If GEMINI_API_KEY is unset
(or the call fails) deterministic rules are used, so the demo can never break on stage."""
import os, re, json, urllib.request, urllib.error

CTX = {"staging": "staging", "stage": "staging", "prod": "prod", "production": "prod", "dev": "dev"}
_VERB = r"(?:was |is |has been )?(?:still )?(?:runs|uses|migrated to|upgraded to|downgraded(?: back)? to|is on)"
RUN = re.compile(rf"^(?P<s>.+?) {_VERB} python (?P<o>[\d.]+?)(?: in (?:the )?(?P<c>\w+)(?: environment)?)?\.?$", re.I)
DEP = re.compile(r"^(?P<s>.+?) (?:depends on|requires) python (?P<o>[\d.]+?)(?: on (?P<d>.+?))?\.?$", re.I)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _load_env():
    """Reads KEY=VALUE lines from <project>/.env (no extra dependency)."""
    try:
        for ln in open(os.path.join(_ROOT, ".env"), encoding="utf-8"):
            if "=" in ln and not ln.lstrip().startswith("#"):
                k, v = ln.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    except OSError: pass
_load_env()

STATE = {"key": None, "err": None, "ext": "rules", "rel": "rules"}
def MODEL(): return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
def key(): return STATE["key"] or os.getenv("GEMINI_API_KEY")
def set_key(k): STATE["key"] = (k or "").strip() or None; STATE["err"] = None
def status(): return {"gemini": bool(key()), "model": MODEL(), "last_error": STATE["err"], "ext": STATE["ext"], "rel": STATE["rel"]}
def test_key():
    r = _gemini('Reply with JSON {"ok": "yes"}', {"type": "OBJECT", "properties": {"ok": {"type": "STRING"}}})
    return {"ok": bool(r), "error": STATE["err"]}

def _gemini(prompt, schema):
    k = key()
    if not k: return None
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL()}:generateContent"
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema}}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "x-goog-api-key": k})
        r = json.load(urllib.request.urlopen(req, timeout=20))
        out = json.loads(r["candidates"][0]["content"]["parts"][0]["text"]); STATE["err"] = None
        return out
    except urllib.error.HTTPError as e:
        STATE["err"] = f"HTTP {e.code}: {e.read().decode(errors='ignore')[:160]}"
    except Exception as e:
        STATE["err"] = f"{type(e).__name__}: {e}"[:200]
    return None

def extract(text):
    """Stage 1: raw text -> {s,p,o,ctx,dep}."""
    schema = {"type": "OBJECT", "properties": {k: {"type": "STRING"} for k in ["s", "p", "o", "ctx", "dep"]},
              "required": ["s", "p", "o"]}
    r = _gemini("Extract ONE (subject, predicate, object) fact. ctx = prod/staging/dev (default prod). "
                "dep = 'Subject|predicate' this fact depends on, else ''. Text: " + text, schema)
    STATE["ext"] = "gemini" if r else "rules"
    if r: r.setdefault("ctx", "prod"); return r
    t = re.sub(r"^(pretty sure|i think|maybe|apparently)\s+", "", text.strip(), flags=re.I)
    m = DEP.match(t)
    if m: return {"s": m["s"], "p": "requires python", "o": m["o"], "ctx": "prod",
                  "dep": f"{m['d']}|runs python" if m["d"] else ""}
    m = RUN.match(t)
    if m: return {"s": m["s"], "p": "runs python", "o": m["o"],
                  "ctx": CTX.get((m["c"] or "prod").lower(), "prod"), "dep": ""}
    m = GENERIC.match(t)
    if m: return {"s": m["s"].strip(), "p": PRED[m["v"].lower()], "o": m["o"].strip(),
                  "ctx": CTX.get((m["c"] or "prod").lower(), "prod"), "dep": ""}
    return None

def relation(new, cand):
    """Stage 3 (semantic part): SAME | REFINES | CONTRADICTS | DIFFERENT_SCOPE | UNRELATED."""
    schema = {"type": "OBJECT", "properties": {"relation": {"type": "STRING", "enum":
              ["SAME", "REFINES", "CONTRADICTS", "DIFFERENT_SCOPE", "UNRELATED"]}, "reason": {"type": "STRING"}},
              "required": ["relation", "reason"]}
    r = _gemini(f"Existing fact: {cand.raw} [context={cand.ctx}]\nNew fact: {new.raw} [context={new.ctx}]\n"
                "Classify the relation. Different environment/context => DIFFERENT_SCOPE.", schema)
    STATE["rel"] = "gemini" if r else "rules"
    if r: return r["relation"], r["reason"]
    if (new.s, new.p) != (cand.s, cand.p): return "UNRELATED", "different entity/attribute"
    if new.ctx != cand.ctx: return "DIFFERENT_SCOPE", f"{new.ctx} vs {cand.ctx}"
    if new.o.lower() == cand.o.lower(): return "SAME", "identical value"
    if new.o.startswith(cand.o + "."): return "REFINES", f"{new.o} extends {cand.o}"
    return "CONTRADICTS", f"{new.o} != {cand.o} in same scope"


# ---- generic (non-Python) facts: "Alice lives in Paris.", "The CEO is Bob.", "Plan costs 49." ----
GENERIC = re.compile(r"^(?P<s>.+?) (?P<v>lives in|moved to|relocated to|works at|works for|joined|migrated to|upgraded to|"
                     r"downgraded to|switched to|uses|runs|has|costs|is|are|was|were) (?P<o>.+?)"
                     r"(?: in (?:the )?(?P<c>prod|production|staging|dev)(?: environment)?)?\.?$", re.I)
PRED = {"lives in": "lives in", "moved to": "lives in", "relocated to": "lives in", "works at": "works at",
        "works for": "works at", "joined": "works at", "migrated to": "uses", "upgraded to": "uses",
        "downgraded to": "uses", "switched to": "uses", "uses": "uses", "runs": "uses", "has": "has",
        "costs": "costs", "is": "is", "are": "is", "was": "is", "were": "is"}
STOP = set("what which who where when is are was were the a an of does do did in on at to for with run runs running "
           "version current currently now live lives how much many".split())
_words = lambda t: set(re.findall(r"[a-z0-9]+", t.lower()))
STATE["qry"] = "rules"

def parse_question(q, nodes):
    """Free-text question -> (subject, predicate or None). Gemini if available, else name/word matching."""
    subs = sorted({n.s for n in nodes})
    if not subs: return None, None
    r = _gemini(f"Known subjects: {subs}. Known predicates: {sorted({n.p for n in nodes})}.\nQuestion: {q}\n"
                "Return the subject (exactly one from the known list) and the predicate (from the list, or empty "
                "string if the question is about everything on that subject).",
                {"type": "OBJECT", "properties": {"s": {"type": "STRING"}, "p": {"type": "STRING"}}, "required": ["s"]})
    if r and r.get("s") in subs:
        STATE["qry"] = "gemini"; preds = {n.p for n in nodes if n.s == r["s"]}
        return r["s"], (r.get("p") if r.get("p") in preds else None)
    STATE["qry"] = "rules"; ql = q.lower(); qw = _words(q)
    s = max((x for x in subs if x.lower() in ql), key=len, default=None)
    if s is None:
        best = max(subs, key=lambda x: len(qw & _words(x)))
        s = best if qw & _words(best) else None
    if s is None: return None, None
    words = qw - STOP; preds = sorted({n.p for n in nodes if n.s == s})
    pb = max(preds, key=lambda p: len(words & _words(p)))
    return s, (pb if words & _words(pb) else None)

def phrase(question, facts_text):
    """Optional: Gemini words the answer, but ONLY from the verified facts we pass in."""
    r = _gemini(f"Question: {question}\nVerified facts (the only source of truth):\n{facts_text}\n"
                "Answer in 1-3 plain sentences using only these facts. Mention any warnings.",
                {"type": "OBJECT", "properties": {"answer": {"type": "STRING"}}, "required": ["answer"]})
    return r["answer"] if r else None
