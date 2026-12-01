"""Appendix B: deterministic fake LLM provider. Failure/malformed logic is exactly as specified."""
import json
import random
import time
from dataclasses import dataclass


class LLMError(Exception):
    """Transient provider failure (think 429 / 5xx)."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    provider: str


MALFORMED_TEXT = "Sure, here's the assessment: tier high, steps: contact caseworker"


class FakeLLMProvider:
    def __init__(self, name, failure_rate=0.0, malformed_rate=0.0, seed=42, latency_s=0.02):
        self.name = name
        self.failure_rate = failure_rate
        self.malformed_rate = malformed_rate
        self._rng = random.Random(seed)
        self.latency_s = latency_s  # spec: ~20 ms; tests/--fast set 0. Does not touch failure logic.

    @staticmethod
    def _tier(note_lc):
        if any(k in note_lc for k in ("weapon", "immediate danger", "plan to harm")):
            return "Critical"
        if any(k in note_lc for k in ("unsafe", "missing", "unsupervised")):
            return "High"
        if any(k in note_lc for k in ("follow-up", "check-in", "documentation update")):
            return "Low"
        return "Medium"

    def complete(self, prompt, case_note):
        if self.latency_s:
            time.sleep(self.latency_s)
        if self._rng.random() < self.failure_rate:
            raise LLMError(f"{self.name}: simulated transient failure")
        if self._rng.random() < self.malformed_rate:
            text = MALFORMED_TEXT
        else:
            tier = self._tier(case_note.lower())
            text = json.dumps({
                "urgency_tier": tier,
                "recommended_next_steps": [
                    "Schedule caseworker contact within 24 hours",
                    "Verify current safety and location",
                ],
                "flags": ["needs_review"] if tier in ("High", "Critical") else [],
                "confidence": 0.7,
            })
        return LLMResponse(
            text=text,
            input_tokens=max(20, len(prompt.split())),
            output_tokens=max(10, len(text.split())),
            provider=self.name,
        )
