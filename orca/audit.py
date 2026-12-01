"""Part 2 audit trail: one JSON line per triage call (+ in-memory copy)."""
import json
from datetime import datetime, timezone


class AuditLog:
    def __init__(self, path=None):
        self.path, self.entries = path, []

    def write(self, entry):
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
        self.entries.append(entry)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry
