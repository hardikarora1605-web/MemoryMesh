"""Data model. A memory is a *node* with TWO timelines (bi-temporal):
   valid_from / valid_to -> when the fact was true in the real world
   recorded_at           -> when the system learned it
Status is a small state machine: ACTIVE -> HISTORICAL | AT_RISK | DISPUTED."""
from dataclasses import dataclass, field, asdict
from typing import Optional

# Provenance: how much we trust each source (0..1)
TRUST = {"CI/CD Pipeline": .95, "DevOps Docs": .90, "QA Lead": .85,
         "Senior Engineer": .85, "Slack Chat": .60, "Intern Slack": .40, "Unverified Note": .40}

@dataclass
class Node:
    id: str; s: str; p: str; o: str; ctx: str; source: str; trust: float
    valid_from: str
    raw: str = ""
    valid_to: Optional[str] = None
    recorded_at: str = ""
    status: str = "ACTIVE"
    superseded_by: Optional[str] = None
    risk_from: Optional[str] = None
    depends_on: list = field(default_factory=list)
    audit: list = field(default_factory=list)   # human-readable "why" trail

    def dict(self):
        d = asdict(self); d["raw_excerpt"] = d.pop("raw"); return d
