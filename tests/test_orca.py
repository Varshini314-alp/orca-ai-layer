import unittest

from helpers import Scripted, good, client
from orca.evaluate import compare, metrics
from orca.providers import FakeLLMProvider, LLMError, MALFORMED_TEXT
from orca.triage import TriageAssistant, find_disallowed

NOTE = "any note"


class ProviderTests(unittest.TestCase):
    def test_failure_malformed_and_rules(self):
        with self.assertRaises(LLMError):
            FakeLLMProvider("p", failure_rate=1.0, latency_s=0).complete("x", "n")
        self.assertEqual(FakeLLMProvider("p", malformed_rate=1.0, latency_s=0).complete("x", "n").text, MALFORMED_TEXT)
        p = FakeLLMProvider("p", latency_s=0)
        self.assertIn('"Critical"', p.complete("x", "Partner has a WEAPON").text)
        self.assertIn('"High"', p.complete("x", "client is missing").text)
        self.assertIn('"Medium"', p.complete("x", "nothing matches").text)

    def test_deterministic(self):
        a = [FakeLLMProvider("p", 0.5, 0.5, seed=7, latency_s=0) for _ in range(2)]
        def run(p):
            out = []
            for _ in range(30):
                try: out.append(p.complete("x", "n").text)
                except LLMError: out.append("ERR")
            return out
        self.assertEqual(run(a[0]), run(a[1]))


class ClientTests(unittest.TestCase):
    def test_retry_then_success_on_primary(self):
        p = Scripted("orca-primary", [LLMError("x"), good()])
        r = client(p, max_attempts=3).complete("prompt", NOTE)
        self.assertTrue(r.ok); self.assertEqual(r.provider, "orca-primary"); self.assertFalse(r.fell_back)

    def test_fallback_after_primary_exhausted_and_usage_adds_up(self):
        p = Scripted("orca-primary", [LLMError("x")] * 2)
        f = Scripted("orca-fallback", [good()])
        c = client(p, f, max_attempts=2)
        r = c.complete("word " * 30, NOTE, feature="triage")
        self.assertTrue(r.fell_back); self.assertEqual(r.provider, "orca-fallback")
        s = c.usage.summary("triage")
        self.assertEqual(s["by_provider"]["orca-primary"]["failures"], 2)
        self.assertEqual(s["input_tokens"], r.input_tokens)
        self.assertAlmostEqual(s["cost_usd"], (r.input_tokens * 0.5 + r.output_tokens * 1.5) / 1e6)

    def test_both_exhausted_failsafe(self):
        c = client(Scripted("orca-primary", [LLMError("a")]), Scripted("orca-fallback", [LLMError("b")]),
                   max_attempts=1, fallback_attempts=1)
        r = c.complete("p", NOTE)
        self.assertFalse(r.ok); self.assertIsNone(r.text); self.assertIsNone(r.provider)


class TriageTests(unittest.TestCase):
    def test_critical_override_holds_when_model_says_false(self):
        for extra in ({"requires_human_review": False}, {}):
            a = TriageAssistant(client(Scripted("orca-primary", [good("Critical", flags=["needs_review"], conf=0.99, **extra)])))
            r = a.triage("C1", NOTE)
            self.assertEqual(r.record["urgency_tier"], "Critical")
            self.assertTrue(r.record["requires_human_review"])
            self.assertIn("critical_override", r.guardrail_events)
            self.assertTrue(a.audit.entries[-1]["guardrail_intervened"])

    def test_invalid_output_triggers_corrective_reprompt(self):
        bad_tier = good().replace('"Low"', '"Severe"')
        for first in ("not json at all", bad_tier):
            p = Scripted("orca-primary", [first, good("Low")])
            a = TriageAssistant(client(p))
            r = a.triage("C2", NOTE)
            self.assertEqual(r.status, "ok"); self.assertTrue(r.retried)
            self.assertEqual(p.calls, 2)
            self.assertEqual(len(a.audit.entries[-1]["raw_model_outputs"]), 2)

    def test_fails_safe_after_budget(self):
        p = Scripted("orca-primary", ["junk"] * 3)
        r = TriageAssistant(client(p), max_corrections=2).triage("C3", NOTE)
        self.assertEqual(p.calls, 3); self.assertEqual(r.status, "failed_safe")
        self.assertTrue(r.record["requires_human_review"]); self.assertIn("triage_failed", r.record["flags"])
        self.assertEqual(r.record["confidence"], 0.0)

    def test_disallowed_language_rejected_retried_and_never_surfaced(self):
        self.assertEqual(find_disallowed(["Prescribed medication Dosage", "Diagnosis needed"]),
                         ["diagnosis", "medication dosage", "prescribe"])  # case-insensitive substring match
        dirty = good(steps=["Schedule psychiatric disorder assessment"])
        a = TriageAssistant(client(Scripted("orca-primary", [dirty, good(steps=["Call client today"])])))
        r = a.triage("C4", NOTE)
        self.assertEqual(r.record["recommended_next_steps"], ["Call client today"])
        self.assertIn("disallowed_language_rejected", r.guardrail_events)
        # persistent violation -> fail safe, offending text absent from the record
        a = TriageAssistant(client(Scripted("orca-primary", [dirty] * 3)))
        r = a.triage("C5", NOTE)
        self.assertEqual(r.status, "failed_safe")
        self.assertNotIn("psychiatric", str(r.record).lower())

    def test_unknown_flag_is_invalid(self):
        p = Scripted("orca-primary", [good(flags=["made_up"]), good()])
        self.assertTrue(TriageAssistant(client(p)).triage("C6", NOTE).retried)

    def test_fallback_served_forces_review(self):
        p = Scripted("orca-primary", [LLMError("x")] * 2); f = Scripted("orca-fallback", [good("Low")])
        r = TriageAssistant(client(p, f, max_attempts=2)).triage("C7", NOTE)
        self.assertEqual(r.served_by, "orca-fallback"); self.assertTrue(r.record["requires_human_review"])
        p = Scripted("orca-primary", [good("Low")])
        self.assertFalse(TriageAssistant(client(p)).triage("C8", NOTE).record["requires_human_review"])

    def test_case_id_injected_and_audit_fields(self):
        a = TriageAssistant(client(Scripted("orca-primary", [good()])))
        a.triage("ABC", NOTE)
        e = a.audit.entries[-1]
        for k in ("case_id", "raw_model_outputs", "validated_output", "retry_happened", "guardrail_intervened", "timestamp"):
            self.assertIn(k, e)
        self.assertEqual(e["validated_output"]["case_id"], "ABC")


class RegressionGateTests(unittest.TestCase):
    def _rows(self, acc_hits, crit_fn):
        rows = [dict(gold="Low", pred="Low" if i < acc_hits else "High", status="ok", review=False,
                     retried=False, cost=0, fallback=False, **{"in": 1, "out": 1}) for i in range(25)]
        rows += [dict(gold="Critical", pred="Low" if i < crit_fn else "Critical", status="ok", review=False,
                      retried=False, cost=0, fallback=False, **{"in": 1, "out": 1}) for i in range(25)]
        return rows

    def test_accuracy_up_but_critical_fn_doubled_is_flagged(self):
        v1 = dict(m=metrics(self._rows(20, 2)))
        v2 = dict(m=metrics(self._rows(25, 4)))
        d = compare(v1, v2)
        self.assertGreater(d["d_accuracy"], 0)
        self.assertTrue(d["critical_fn_regressed"])


if __name__ == "__main__":
    unittest.main()
