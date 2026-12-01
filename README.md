# ORCA AI Layer — LLM Triage Assistant with Guardrails & Evaluation

Python 3.10+, standard library only. No network, no API keys.

## Run

```bash
python -m unittest discover -s tests -v          # 13 tests
python -m orca.evaluate                          # eval, v1 vs v2 (10 cases, real 20 ms latency)
python -m orca.evaluate --fast --runs 100        # 1000 case-runs, no sleeps: stable rates, exercises fallback
python -m orca.evaluate --fast --runs 100 --gate # exit code 1 if v2 has MORE Critical false negatives than v1
python -m orca.evaluate --audit-out audit.jsonl  # also dump the audit trail (JSONL)
```
Triage a single note from code:
```python
from orca.evaluate import build_client
from orca.triage import TriageAssistant
r = TriageAssistant(build_client(), "v2").triage("C99", "Client reports partner has a weapon.")
print(r.record, r.status, r.served_by)
```
Sample outputs: `eval_output_default.txt`, `eval_output_runs100.txt`.

## Layout
| File | Role |
|---|---|
| `orca/providers.py` | Appendix B `FakeLLMProvider`, `LLMError`, `LLMResponse` (logic unchanged; `latency_s` param only so tests/`--fast` can skip the 20 ms sleep) |
| `orca/client.py` | Part 1: retry+backoff on primary, fallback, `UsageTracker` (per feature/provider tokens & $), fail-safe `CompletionResult` |
| `orca/triage.py` | Part 2: validation, corrective re-prompt, Critical override, disallowed-language guardrail, fail-safe record, audit |
| `orca/prompts.py` | v1 and v2 prompts |
| `orca/evaluate.py` | Part 3/4 harness |
| `orca/audit.py`, `orca/cases.py` | audit log, Appendix A cases |

## Provider configuration (Part 4)
| | failure_rate | malformed_rate | $/1M in | $/1M out | seed |
|---|---|---|---|---|---|
| orca-primary | 0.15 | 0.05 | 3.00 | 15.00 | S |
| orca-fallback | 0.02 | 0.25 | 0.50 | 1.50 | S+1 |

Client: primary `max_attempts=2` with exponential backoff (50 ms, doubling), then fallback `fallback_attempts=2`.
I chose 2 (not 3) primary attempts because at 15% failure, 3 attempts reaches the fallback only ~0.3% of calls (0.15³), so
the fallback path would be almost untested; 2 attempts gives ~2.25%. Both are constructor arguments.

## Behaviour
- **Fail-safe (client):** both providers exhausted → `CompletionResult(ok=False, text=None, provider=None)`; never raises.
- **Validation:** strict JSON, tier in allowed set, non-empty string steps, flags only from a fixed vocabulary
  (`needs_review, self_harm_risk, weapon_present, minor_at_risk, unsafe_housing, missed_contact, triage_failed`), confidence in [0,1].
  Invalid → corrective re-prompt naming the errors. Up to 2 corrections (3 model responses max per case), then fail-safe.
- **Critical override (code, not prompt):** `Critical` ⇒ `requires_human_review=True` always; logged as `critical_override` when the model hadn't asked for review.
- **Disallowed language:** implemented as **reject + retry** (same budget as schema errors); persistent violation ⇒ fail-safe, offending text never reaches the caseworker. Case-insensitive *substring* match (over-inclusive on purpose).
- **Fail-safe triage record:** tier `High`, confidence `0.0`, flags `[needs_review, triage_failed]`, review `True`, steps tell the caseworker to triage manually.
- **Human review is required when any of:** Critical; model flag `needs_review`; model asked; confidence < 0.5; result served by the fallback (`fallback_forces_review`, default on, one-line switch); fail-safe. Reasons are in the audit entry (`review_reasons`).
- **Audit:** one JSONL line per call: case_id, input note, **all** raw model outputs, validated output, retry flag, guardrail events, served_by, tokens, cost, UTC timestamp.

## Assumptions
1. The fake output has no `case_id` / `requires_human_review`; both are set by code.
2. Failed (LLMError) calls carry no token usage, so they count as failures at 0 tokens/$0. Real providers may bill some failures.
3. The prompt is passed as `prompt`, the note separately as `case_note`, mirroring the fake's signature. A real wrapper would render both into the request, so real input tokens would include the note.
4. **The fake ignores prompt content** (keyword rules on the note only). So v1→v2 changes cost/tokens but cannot change predicted tiers; the real v1/v2 difference (rubric, few-shot, "escalate when uncertain") only becomes visible with a real model. The harness' regression logic is exercised on synthetic rows in `tests/test_orca.py` (accuracy +, Critical FN doubled ⇒ flagged).
5. Failed-safe cases count as predicted `High` in eval, so a failed-safe on a gold-Critical case is a Critical false negative. The report separately counts Critical FNs that were *not* routed to human review.
6. Fake keyword rules misclassify C02, C04, C05, C08, C10 (50% agreement, identical for v1/v2). That's a property of the fake, not the pipeline. The 0% Critical FN is likewise partly a property of the fake's keywords; failures only reach it through malformed/exhausted calls, which the pipeline absorbs via retries.
7. The disallowed-language guardrail never fires on the fake provider (it never emits those terms); it is tested with scripted providers.
