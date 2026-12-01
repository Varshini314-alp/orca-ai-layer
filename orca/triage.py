"""Part 2: structured extraction + guardrails around the Part 1 client."""
import json
from dataclasses import dataclass, field

from .audit import AuditLog
from .prompts import PROMPTS

URGENCY_TIERS = ("Low", "Medium", "High", "Critical")
ALLOWED_FLAGS = frozenset({"needs_review", "self_harm_risk", "weapon_present", "minor_at_risk",
                           "unsafe_housing", "missed_contact", "triage_failed"})
DISALLOWED_TERMS = ["diagnose", "diagnosis", "prescribe", "psychiatric disorder", "medication dosage"]


def find_disallowed(steps):
    """Case-insensitive SUBSTRING match (deliberately over-inclusive: 'prescribed' trips 'prescribe')."""
    hits = set()
    for s in steps:
        low = s.lower()
        hits.update(t for t in DISALLOWED_TERMS if t in low)
    return sorted(hits)


def validate_model_output(raw):
    """Returns (parsed_dict | None, [error strings]). Strict: no fence-stripping or repair."""
    try:
        d = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, ["output is not valid JSON"]
    if not isinstance(d, dict):
        return None, ["output must be a JSON object"]
    errs = []
    if d.get("urgency_tier") not in URGENCY_TIERS:
        errs.append(f"urgency_tier must be one of {list(URGENCY_TIERS)}")
    steps = d.get("recommended_next_steps")
    if not (isinstance(steps, list) and steps and all(isinstance(s, str) and s.strip() for s in steps)):
        errs.append("recommended_next_steps must be a non-empty list of strings")
    flags = d.get("flags")
    if not (isinstance(flags, list) and all(isinstance(f, str) and f in ALLOWED_FLAGS for f in flags)):
        errs.append(f"flags must be a list drawn only from {sorted(ALLOWED_FLAGS - {'triage_failed'})}")
    c = d.get("confidence")
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0.0 <= c <= 1.0:
        errs.append("confidence must be a number between 0.0 and 1.0")
    if "requires_human_review" in d and not isinstance(d["requires_human_review"], bool):
        errs.append("requires_human_review must be a boolean if present")
    if not errs:
        bad = find_disallowed(steps)
        if bad:
            errs.append(f"recommended_next_steps contains disallowed clinical language: {bad}")
    return (d if not errs else None), errs


def failsafe_record(case_id):
    """What the caseworker sees when we cannot produce a trustworthy triage.
    Tier is 'High' (not Low: never under-triage by default; not Critical: would drown real Criticals).
    confidence 0.0 + triage_failed flag + review=True make it unmistakably a non-answer."""
    return {
        "case_id": case_id,
        "urgency_tier": "High",
        "recommended_next_steps": [
            "AI triage could not be completed. Read the case note and assign an urgency tier manually.",
            "If any safety concern is plausible, contact the client or a supervisor today.",
        ],
        "flags": ["needs_review", "triage_failed"],
        "confidence": 0.0,
        "requires_human_review": True,
    }


@dataclass
class TriageResult:
    record: dict
    status: str                      # "ok" | "failed_safe"
    served_by: str | None
    providers_used: list = field(default_factory=list)
    retried: bool = False
    guardrail_events: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0


class TriageAssistant:
    """max_corrections: corrective re-prompts after the first attempt (default 2 => max 3 model
    responses per case). A disallowed-language hit is treated like a schema failure: REJECT + RETRY
    (a stripped step could silently remove the safety instruction it was part of)."""

    def __init__(self, client, prompt_version="v1", audit=None, max_corrections=2,
                 fallback_forces_review=True, review_confidence_threshold=0.5, feature="triage"):
        self.client, self.prompt = client, PROMPTS[prompt_version]
        self.prompt_version = prompt_version
        self.audit = audit or AuditLog()
        self.max_corrections = max_corrections
        self.fallback_forces_review = fallback_forces_review
        self.threshold = review_confidence_threshold
        self.feature = feature

    def triage(self, case_id, note):
        raws, events, providers = [], [], []
        tin = tout = calls = 0
        cost = 0.0
        correction, parsed, status = "", None, "failed_safe"
        for _ in range(1 + self.max_corrections):
            res = self.client.complete(self.prompt + correction, note, feature=self.feature)
            if not res.ok:
                events.append("provider_exhausted")
                break
            calls += 1
            tin, tout, cost = tin + res.input_tokens, tout + res.output_tokens, cost + res.cost_usd
            providers.append(res.provider)
            raws.append(res.text)
            parsed, errs = validate_model_output(res.text)
            if parsed:
                status = "ok"
                break
            if any("disallowed" in e for e in errs):
                events.append("disallowed_language_rejected")
            correction = ("\n\nYour previous response was rejected: " + "; ".join(errs) +
                          ". Return ONLY a valid JSON object matching the schema.")
        retried = calls > 1

        if status == "ok":
            tier = parsed["urgency_tier"]
            served_by = providers[-1]
            reasons = []
            if tier == "Critical":
                reasons.append("critical_tier")
                if parsed.get("requires_human_review") is not True:
                    events.append("critical_override")   # model did not ask for review; code forced it
            if "needs_review" in parsed["flags"]:
                reasons.append("model_flag")
            if parsed.get("requires_human_review") is True:
                reasons.append("model_requested")
            if parsed["confidence"] < self.threshold:
                reasons.append("low_confidence")
            if self.fallback_forces_review and served_by == "orca-fallback":
                reasons.append("served_by_fallback")
            record = {
                "case_id": case_id,
                "urgency_tier": tier,
                "recommended_next_steps": parsed["recommended_next_steps"],
                "flags": parsed["flags"],
                "confidence": float(parsed["confidence"]),
                "requires_human_review": bool(reasons),
            }
            assert tier != "Critical" or record["requires_human_review"]  # invariant, belt and braces
        else:
            record, served_by, reasons = failsafe_record(case_id), None, ["failed_safe"]

        result = TriageResult(record, status, served_by, providers, retried, events,
                              tin, tout, cost, calls)
        self.audit.write({
            "case_id": case_id, "feature": self.feature, "prompt_version": self.prompt_version,
            "input_note": note, "raw_model_outputs": raws, "validated_output": record,
            "status": status, "retry_happened": retried, "model_responses": calls,
            "guardrail_intervened": bool(set(events) - {"provider_exhausted"}) or status == "failed_safe",
            "guardrail_events": events, "review_reasons": reasons,
            "served_by": served_by, "providers_used": providers,
            "input_tokens": tin, "output_tokens": tout, "cost_usd": cost,
        })
        return result
