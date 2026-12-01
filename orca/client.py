"""Part 1: retrying client with fallback, token/cost tracking, documented fail-safe."""
import time
from dataclasses import dataclass, field

from .providers import LLMError

# Part 4 rate table: USD per 1M tokens (input, output)
RATES = {"orca-primary": (3.00, 15.00), "orca-fallback": (0.50, 1.50)}


def cost_usd(provider, input_tokens, output_tokens, rates=RATES):
    rin, rout = rates[provider]
    return (input_tokens * rin + output_tokens * rout) / 1_000_000


@dataclass
class CompletionResult:
    """What complete() always returns. Never raises for provider failure.

    FAIL-SAFE PATH: if primary (max_attempts) and fallback (fallback_attempts) are all
    exhausted, returns ok=False, text=None, provider=None, zero tokens, error=<last error>.
    The caller must treat that as 'no AI output' (the triage layer turns it into a
    human-review-required record). Failed attempts have no token accounting: LLMError
    carries no usage, so they are counted as failures with 0 tokens / $0.
    """
    ok: bool
    text: str | None
    provider: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    attempts: list = field(default_factory=list)  # [(provider, "ok" | "error: ...")]
    error: str | None = None

    @property
    def fell_back(self):
        return self.ok and self.provider != self.attempts[0][0]


class UsageTracker:
    def __init__(self, rates=RATES):
        self.rates = rates
        self.calls = []

    def record(self, feature, provider, ok, input_tokens=0, output_tokens=0):
        c = cost_usd(provider, input_tokens, output_tokens, self.rates) if ok else 0.0
        self.calls.append(dict(feature=feature, provider=provider, ok=ok,
                               input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=c))
        return c

    def summary(self, feature=None):
        rows = [c for c in self.calls if feature is None or c["feature"] == feature]
        by_provider = {}
        for c in rows:
            p = by_provider.setdefault(c["provider"], dict(calls=0, failures=0, input_tokens=0,
                                                           output_tokens=0, cost_usd=0.0))
            p["calls"] += 1
            p["failures"] += 0 if c["ok"] else 1
            p["input_tokens"] += c["input_tokens"]
            p["output_tokens"] += c["output_tokens"]
            p["cost_usd"] += c["cost_usd"]
        return dict(
            calls=len(rows),
            input_tokens=sum(c["input_tokens"] for c in rows),
            output_tokens=sum(c["output_tokens"] for c in rows),
            cost_usd=sum(c["cost_usd"] for c in rows),
            by_provider=by_provider,
        )


class LLMClient:
    def __init__(self, primary, fallback, max_attempts=3, fallback_attempts=2,
                 backoff_base_s=0.05, sleep=time.sleep, tracker=None):
        self.primary, self.fallback = primary, fallback
        self.max_attempts, self.fallback_attempts = max_attempts, fallback_attempts
        self.backoff_base_s, self._sleep = backoff_base_s, sleep
        self.usage = tracker or UsageTracker()

    def _try(self, provider, attempts_allowed, prompt, case_note, feature, log):
        last = None
        for i in range(attempts_allowed):
            try:
                resp = provider.complete(prompt, case_note)
            except LLMError as e:
                last = str(e)
                log.append((provider.name, f"error: {e}"))
                self.usage.record(feature, provider.name, ok=False)
                if i < attempts_allowed - 1 and self.backoff_base_s:
                    self._sleep(self.backoff_base_s * 2 ** i)  # exponential backoff
                continue
            log.append((provider.name, "ok"))
            c = self.usage.record(feature, provider.name, True, resp.input_tokens, resp.output_tokens)
            return resp, c, None
        return None, 0.0, last

    def complete(self, prompt, case_note, feature="triage"):
        log, err = [], None
        for provider, n in ((self.primary, self.max_attempts), (self.fallback, self.fallback_attempts)):
            resp, c, err = self._try(provider, n, prompt, case_note, feature, log)
            if resp:
                return CompletionResult(True, resp.text, resp.provider, resp.input_tokens,
                                        resp.output_tokens, c, log)
        return CompletionResult(False, None, None, attempts=log, error=err)
