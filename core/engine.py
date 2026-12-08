"""MemoryMesh engine: the deterministic state machine. LLM output is only an input to the policy below."""
import datetime as dt, networkx as nx
from .models import Node, TRUST
from .vector import VectorIndex
from . import llm

HALF_LIFE = {"runs python": 90}      # volatile predicates decay (days); static ones never decay
GAP, TIE = 0.20, 0.10                # trust gap to quarantine / tie band => human review
LIVE = ("ACTIVE", "AT_RISK")

def view(n, at):
    """Bi-temporal read: status of node n as it looked on date `at`."""
    if n.valid_from > at: return None
    if n.valid_to and at >= n.valid_to: return "HISTORICAL"
    if n.status == "HISTORICAL": return "ACTIVE"   # not yet superseded on that date
    if n.status == "AT_RISK" and n.risk_from and at < n.risk_from: return "ACTIVE"
    return n.status

class MemoryMesh:
    def __init__(self): self.vec = VectorIndex(); self.reset()
    def reset(self):
        self.g, self.N, self.seq, self.log = nx.DiGraph(), {}, 0, []
        self.vec.clear()
    def _l(self, m): self.log.append(m)

    # ---- Stage 1: extraction ----
    def ingest_text(self, text, source, date, ctx=None):
        self.log = []
        t = llm.extract(text)
        if not t: self._l("1 Extraction failed: no triple found"); return None
        return self._ingest(t["s"], t["p"], t["o"], ctx or t.get("ctx") or "prod", source, date, text, t.get("dep"))
    def ingest_triple(self, s, p, o, ctx, source, date, raw=None, dep=None):
        self.log = []
        return self._ingest(s, p, o, ctx, source, date, raw or f"{s} {p} {o}.", dep)

    def _ingest(self, s, p, o, ctx, source, date, raw, dep):
        self.seq += 1
        n = Node(f"m{self.seq}", s, p, o, ctx, source, TRUST.get(source, .5), date, raw,
                 recorded_at=dt.datetime.now().strftime("%H:%M:%S"))
        self._l(f"▶ {date}  {raw}")
        self._l(f"1 Extracted triple ({s}, {p}, {o}) ctx={ctx} src={source} trust={n.trust}")
        # ---- Stage 2: hybrid retrieval = entity index (graph) UNION semantic top-k (vector) ----
        ent = [x for x in self.N.values() if (x.s, x.p) == (s, p) and x.status in LIVE]
        sem = [self.N[i] for i, _ in self.vec.search(raw, 5) if i in self.N and self.N[i].status in LIVE]
        cands = list({c.id: c for c in ent + sem}.values())
        self._l(f"2 Retrieved {len(cands)} candidate(s): {len(ent)} via entity index, {len(sem)} via vector ({self.vec.kind})")
        # ---- Stage 3: semantic relation (LLM/rules) -> deterministic policy ----
        rel = [(c, *llm.relation(n, c)) for c in cands]
        for c, r, why in rel: self._l(f"   vs {c.id} ({c.o}/{c.ctx}): {r} - {why}")
        verdict, hit, store = "NEW", None, True
        same = next(((c, r) for c, r, _ in rel if r in ("SAME", "REFINES")), None)
        conf = next((c for c, r, _ in rel if r == "CONTRADICTS"), None)
        if same:
            hit, store = same[0], False; verdict = "REFINE"
            if same[1] == "SAME": hit.trust = round(1 - (1 - hit.trust) * (1 - n.trust * .5), 2); hit.audit.append(f"corroborated by {source}")
            else: hit.o = n.o; hit.audit.append(f"detail added by {source}")
        elif conf:
            hit = conf
            if n.valid_from < conf.valid_from:
                verdict = "DISPUTED"; n.audit.append(f"claim older than current fact {conf.id}")
            elif conf.trust - n.trust > GAP:
                verdict = "DISPUTED"; n.audit.append(f"quarantined: {source} ({n.trust}) contradicts {conf.source} ({conf.trust})")
            elif abs(conf.trust - n.trust) < TIE and n.valid_from == conf.valid_from:
                verdict = "DISPUTED"; conf.status = "DISPUTED"
                msg = "equal-trust conflict on same date: human review"; n.audit.append(msg); conf.audit.append(msg)
            else: verdict = "SUPERSEDE"
        elif any(r == "DIFFERENT_SCOPE" for _, r, _ in rel): verdict = "COEXIST"
        self._l(f"3 Policy verdict: {verdict}   [extract={llm.STATE['ext']}, classify={llm.STATE['rel']}]")
        # ---- Stage 4: graph mutation (code, not LLM) ----
        if dep:
            t = next((x for x in self.N.values() if f"{x.s}|{x.p}" == dep and x.status in LIVE and x.ctx == ctx), None)
            if t: n.depends_on = [t.id]; self._l(f"   DEPENDS_ON -> {t.id} ({t.s}={t.o})")
        if verdict == "DISPUTED": n.status = "DISPUTED"
        if verdict == "SUPERSEDE":
            hit.status, hit.valid_to, hit.superseded_by = "HISTORICAL", date, n.id
            hit.audit.append(f"superseded by {n.id} ({hit.o} -> {n.o})")
        if store:
            self.N[n.id] = n; self.g.add_node(n.id)
            for d in n.depends_on: self.g.add_edge(n.id, d, type="DEPENDS_ON")
            if verdict == "SUPERSEDE": self.g.add_edge(hit.id, n.id, type="SUPERSEDED_BY")
            self.vec.add(n.id, raw)
        # ---- Stage 5: ripple - flag dependents up to 2 hops ----
        flagged = self._ripple(hit, date, n) if verdict == "SUPERSEDE" else []
        self._l(f"4 Mutation applied. 5 Ripple: {len(flagged)} downstream memor{'y' if len(flagged)==1 else 'ies'} flagged AT_RISK")
        return {"verdict": verdict, "node": n.id if store else hit.id, "flagged": flagged}

    def _ripple(self, old, date, new):
        seen, frontier, out = {old.id}, [old.id], []
        for _hop in range(2):
            nxt = []
            for x in frontier:
                for p_, _, e in self.g.in_edges(x, data=True):
                    if e["type"] == "DEPENDS_ON" and p_ not in seen:
                        seen.add(p_); nxt.append(p_); m = self.N[p_]
                        if m.status == "ACTIVE":
                            m.status, m.risk_from = "AT_RISK", date
                            m.audit.append(f"AT_RISK: upstream {old.id} changed {old.o} -> {new.o}"); out.append(m.id)
            frontier = nxt
        return out

    # ---- Context-aware, time-travel retrieval ----
    def conf(self, n, at):
        h = HALF_LIFE.get(n.p)
        if not h: return n.trust
        age = (dt.date.fromisoformat(at) - dt.date.fromisoformat(n.valid_from)).days
        return round(n.trust * 0.5 ** (max(age, 0) / h), 2)

    def query(self, subject, predicate="runs python", at=None, ctx=None):
        at = at or max([n.valid_from for n in self.N.values()] or [dt.date.today().isoformat()])
        M = [n for n in self.N.values() if (n.s, n.p) == (subject, predicate)]
        A = [n for n in M if view(n, at) in LIVE and (not ctx or n.ctx == ctx)]
        W = [n for n in self.N.values() if view(n, at) == "AT_RISK"]
        Q = [n for n in M if view(n, at) == "DISPUTED"]
        H = [n for n in M if view(n, at) == "HISTORICAL"]
        mm = {"at": at, "answer": [{"id": n.id, "value": n.o, "ctx": n.ctx, "source": n.source, "confidence": self.conf(n, at)} for n in A],
              "warnings": [f"{n.s} ({n.p} {n.o}) needs review: {n.audit[-1]}" for n in W],
              "ignored": [f"{n.o} from {n.source} (quarantined)" for n in Q],
              "history": [f"{n.o} valid until {n.valid_to}" for n in H]}
        # Baseline: plain similarity RAG over ALL stored text, no status/time/provenance awareness
        hits = self.vec.search(f"{subject} {predicate}", 5)
        vals = sorted({self.N[i].o for i, _ in hits if i in self.N})
        rag = {"retrieved": [{"text": self.N[i].raw, "similarity": s} for i, s in hits if i in self.N],
               "answer": f"Conflicting evidence: {', '.join(vals)}" if len(vals) > 1 else (vals[0] if vals else "no data")}
        return {"memorymesh": mm, "rag": rag}

    def ask(self, question, at=None):
        """Free-text question -> verified, time-aware answer (+ naive-RAG baseline for comparison)."""
        at = at or max([n.valid_from for n in self.N.values()] or [dt.date.today().isoformat()])
        s, p = llm.parse_question(question, list(self.N.values()))
        M = [n for n in self.N.values() if n.s == s and (p is None or n.p == p)] if s else []
        groups = {}
        for n in M:
            g = groups.setdefault(n.p, {"s": n.s, "p": n.p, "current": [], "history": [], "ignored": []})
            v = view(n, at)
            if v in LIVE: g["current"].append({"value": n.o, "ctx": n.ctx, "source": n.source, "confidence": self.conf(n, at)})
            elif v == "HISTORICAL": g["history"].append(f"{n.o} until {n.valid_to}")
            elif v == "DISPUTED": g["ignored"].append(f"{n.o} from {n.source} (quarantined)")
        warn = sorted({f"{self.N[a].s} ({self.N[a].p} {self.N[a].o}) needs review: {self.N[a].audit[-1]}"
                       for n in M for a in nx.ancestors(self.g, n.id) if view(self.N[a], at) == "AT_RISK"})
        facts = "\n".join(f"{g['s']} {g['p']}: " + (", ".join(f"{c['value']} ({c['ctx']})" for c in g["current"]) or "none valid at this date")
                          + (f"; ignored: {g['ignored']}" if g["ignored"] else "") for g in groups.values())
        facts += "".join(f"\nWARNING: {w}" for w in warn)
        mm = {"at": at, "groups": list(groups.values()), "warnings": warn,
              "nl": llm.phrase(question, facts) if groups else None,
              "message": None if groups else "I have no memory about that yet. Ingest some facts first."}
        hits = [(self.N[i], sc) for i, sc in self.vec.search(question, 5) if i in self.N]
        by = {}
        for n, _ in hits: by.setdefault((n.s, n.p), set()).add(n.o)
        parts = [f"Conflicting evidence for {k[0]} {k[1]}: {', '.join(sorted(v))}" if len(v) > 1 else f"{k[0]} {k[1]}: {next(iter(v))}"
                 for k, v in by.items()]
        rag = {"retrieved": [{"text": n.raw, "similarity": sc} for n, sc in hits], "answer": "; ".join(parts) or "no data"}
        return {"parsed": {"s": s, "p": p, "via": llm.STATE["qry"]}, "memorymesh": mm, "rag": rag}

    def state(self):
        return {"nodes": [n.dict() for n in self.N.values()],
                "edges": [{"src": a, "dst": b, "type": d["type"]} for a, b, d in self.g.edges(data=True)],
                "log": self.log, "vector_backend": self.vec.kind}
