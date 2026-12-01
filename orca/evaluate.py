"""Part 3/4 eval harness.  Run:  python -m orca.evaluate  [--runs N] [--seed S] [--fast] [--gate]"""
import argparse
import json
import sys

from .audit import AuditLog
from .cases import CASES
from .client import LLMClient, RATES, cost_usd
from .providers import FakeLLMProvider
from .triage import TriageAssistant, URGENCY_TIERS

RANK = {t: i for i, t in enumerate(URGENCY_TIERS)}


def build_client(seed=42, fast=False):
    lat = 0.0 if fast else 0.02
    primary = FakeLLMProvider("orca-primary", failure_rate=0.15, malformed_rate=0.05, seed=seed, latency_s=lat)
    fallback = FakeLLMProvider("orca-fallback", failure_rate=0.02, malformed_rate=0.25, seed=seed + 1, latency_s=lat)
    return LLMClient(primary, fallback, max_attempts=2, fallback_attempts=2,
                     backoff_base_s=0 if fast else 0.05)


def metrics(rows):
    n = len(rows)
    crit = [r for r in rows if r["gold"] == "Critical"]
    fn = [r for r in crit if RANK[r["pred"]] < RANK["Critical"]]
    fn_unrouted = [r for r in fn if not r["review"]]      # missed Critical AND not sent to a human
    under = [r for r in rows if RANK[r["pred"]] < RANK[r["gold"]]]
    over = [r for r in rows if RANK[r["pred"]] > RANK[r["gold"]]]
    conf = {g: {p: 0 for p in URGENCY_TIERS} for g in URGENCY_TIERS}
    for r in rows:
        conf[r["gold"]][r["pred"]] += 1
    return dict(
        n=n,
        accuracy=sum(r["gold"] == r["pred"] for r in rows) / n,
        crit_n=len(crit), crit_fn=len(fn), crit_fn_rate=(len(fn) / len(crit)) if crit else 0.0,
        crit_fn_unrouted=len(fn_unrouted),
        under_rate=len(under) / n, over_rate=len(over) / n,
        failed_safe=sum(r["status"] == "failed_safe" for r in rows),
        retried=sum(r["retried"] for r in rows),
        review_rate=sum(r["review"] for r in rows) / n,
        avg_cost=sum(r["cost"] for r in rows) / n,
        avg_tokens=sum(r["in"] + r["out"] for r in rows) / n,
        confusion=conf,
    )


def run_version(version, runs, seed, fast):
    client = build_client(seed, fast)       # same seeds for every version => paired comparison
    audit = AuditLog()
    assistant = TriageAssistant(client, version, audit=audit)
    rows = []
    for r in range(runs):
        for cid, note, gold in CASES:
            res = assistant.triage(f"{cid}" if runs == 1 else f"{cid}#r{r}", note)
            rows.append(dict(gold=gold, pred=res.record["urgency_tier"], status=res.status,
                             review=res.record["requires_human_review"], retried=res.retried,
                             cost=res.cost_usd, **{"in": res.input_tokens, "out": res.output_tokens},
                             fallback=("orca-fallback" in res.providers_used)))
    usage = client.usage.summary()
    fb = usage["by_provider"].get("orca-fallback", dict(calls=0, failures=0, input_tokens=0, output_tokens=0, cost_usd=0.0))
    all_at_primary = sum(cost_usd("orca-primary", c["input_tokens"], c["output_tokens"])
                         for c in client.usage.calls if c["ok"])
    return dict(version=version, m=metrics(rows), usage=usage, audit=audit,
                fallback_cases=sum(r["fallback"] for r in rows), n=len(rows), fb=fb,
                counterfactual_all_primary=all_at_primary)


def compare(base, cand):
    """Regression diff. critical_fn_regressed is the signal that matters; accuracy gain never offsets it here."""
    b, c = base["m"], cand["m"]
    return dict(
        d_accuracy=c["accuracy"] - b["accuracy"],
        d_crit_fn_rate=c["crit_fn_rate"] - b["crit_fn_rate"],
        d_crit_fn=c["crit_fn"] - b["crit_fn"],
        d_avg_cost=c["avg_cost"] - b["avg_cost"],
        critical_fn_regressed=c["crit_fn"] > b["crit_fn"],
    )


def report(res):
    m, u = res["m"], res["usage"]
    print(f"\n=== Prompt {res['version']}  ({m['n']} case-runs) ===")
    print(f"Tier agreement:            {m['accuracy']:.1%}")
    print(f"Critical false negatives:  {m['crit_fn']}/{m['crit_n']} = {m['crit_fn_rate']:.1%}"
          f"   (of which NOT routed to human review: {m['crit_fn_unrouted']})")
    print(f"Under-triage / over-triage: {m['under_rate']:.1%} / {m['over_rate']:.1%}")
    print(f"Failed-safe results:       {m['failed_safe']}   cases needing a re-prompt: {m['retried']}   human-review rate: {m['review_rate']:.1%}")
    print(f"Avg tokens / case:         {m['avg_tokens']:.0f}   Avg cost / case: ${m['avg_cost']:.6f}   Total: ${u['cost_usd']:.6f}")
    print("Confusion (rows=gold, cols=pred):")
    print("  " + " " * 9 + "".join(f"{t:>9}" for t in URGENCY_TIERS))
    for g in URGENCY_TIERS:
        print(f"  {g:<9}" + "".join(f"{m['confusion'][g][p]:>9}" for p in URGENCY_TIERS))
    print("Reliability (provider calls incl. failures):")
    for p, s in u["by_provider"].items():
        print(f"  {p:<14} calls={s['calls']:<4} transient_failures={s['failures']:<3} tokens(in/out)={s['input_tokens']}/{s['output_tokens']}  cost=${s['cost_usd']:.6f}")
    share = res["fb"]["cost_usd"] / u["cost_usd"] if u["cost_usd"] else 0
    print(f"  Fallback served {res['fallback_cases']}/{res['n']} case-runs; fallback = {share:.1%} of spend; "
          f"same tokens at primary rates would cost ${res['counterfactual_all_primary']:.6f} "
          f"(actual ${u['cost_usd']:.6f})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1, help="repeat the 10 cases N times (more stable rates)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true", help="no simulated latency/backoff sleeps")
    ap.add_argument("--gate", action="store_true", help="exit 1 if v2 has more Critical false negatives than v1")
    ap.add_argument("--audit-out", help="write v1+v2 audit JSONL to this path")
    a = ap.parse_args(argv)
    v1, v2 = (run_version(v, a.runs, a.seed, a.fast) for v in ("v1", "v2"))
    report(v1); report(v2)
    d = compare(v1, v2)
    print("\n=== Regression: v1 -> v2 ===")
    print(f"Tier agreement:        {d['d_accuracy']:+.1%}")
    print(f"Critical FN rate:      {d['d_crit_fn_rate']:+.1%} ({d['d_crit_fn']:+d} cases)")
    print(f"Avg cost / case:       {d['d_avg_cost']:+.6f} USD")
    print("!! CRITICAL FALSE-NEGATIVES REGRESSED" if d["critical_fn_regressed"] else "Critical false-negatives did not regress.")
    print("\nNote: the Appendix B fake provider ignores prompt content, so v1/v2 differ in tokens/cost only;\n"
          "tier predictions come from its keyword rules. See README.")
    if a.audit_out:
        for r in (v1, v2):
            r["audit"].path = a.audit_out
            for e in r["audit"].entries:
                with open(a.audit_out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(e) + "\n")
    return 1 if (a.gate and d["critical_fn_regressed"]) else 0


if __name__ == "__main__":
    sys.exit(main())
