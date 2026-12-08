"""Semantic index. Uses ChromaDB when it works, else a bag-of-words cosine fallback.
Key point for the pitch: 'Server A runs Python 3.10' vs '...3.12' score ~0.95+ here,
so similarity alone can NEVER tell a contradiction from a duplicate."""
import math, re, collections
_tok = lambda t: re.findall(r"[a-z0-9.]+", t.lower())

class VectorIndex:
    NAME = "memorymesh"          # Chroma needs 3+ chars

    def __init__(self):
        self.docs, self.col, self.kind = {}, None, "bow-fallback"
        try:
            import chromadb
            self.client = chromadb.Client()
            self.col = self.client.get_or_create_collection(self.NAME)
            self.kind = "chromadb"          # only set AFTER setup succeeded
        except Exception as e:
            print("[vector] ChromaDB unavailable, using fallback:", e)

    def clear(self):
        self.docs = {}
        if self.kind == "chromadb":
            try:
                try: self.client.delete_collection(self.NAME)
                except Exception: pass
                self.col = self.client.create_collection(self.NAME)
            except Exception as e:
                print("[vector] Chroma reset failed, using fallback:", e)
                self.col, self.kind = None, "bow-fallback"

    def add(self, id, text):
        self.docs[id] = text
        if self.col:
            try: self.col.upsert(ids=[id], documents=[text])
            except Exception as e:
                print("[vector] Chroma add failed, using fallback:", e)
                self.col, self.kind = None, "bow-fallback"

    def search(self, text, k=5):
        if not self.docs: return []
        if self.col:
            try:
                r = self.col.query(query_texts=[text], n_results=min(k, len(self.docs)))
                return [(i, round(1 - d / 2, 3)) for i, d in zip(r["ids"][0], r["distances"][0])]
            except Exception as e:
                print("[vector] Chroma query failed, using fallback:", e)
                self.col, self.kind = None, "bow-fallback"
        q = collections.Counter(_tok(text)); out = []
        for i, d in self.docs.items():
            v = collections.Counter(_tok(d))
            n = math.sqrt(sum(x*x for x in q.values())) * math.sqrt(sum(x*x for x in v.values()))
            out.append((i, round(sum(q[w]*v[w] for w in q) / n, 3) if n else 0))
        return sorted(out, key=lambda x: -x[1])[:k]