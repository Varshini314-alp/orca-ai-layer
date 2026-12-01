from orca.client import LLMClient
from orca.providers import LLMError, LLMResponse
import json


class Scripted:
    """Provider that replays a script of strings (returned as text) or Exceptions."""
    def __init__(self, name, script):
        self.name, self.script, self.calls = name, list(script), 0

    def complete(self, prompt, note):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(item, max(20, len(prompt.split())), max(10, len(item.split())), self.name)


def good(tier="Low", steps=None, flags=None, conf=0.7, **extra):
    return json.dumps({"urgency_tier": tier,
                       "recommended_next_steps": steps or ["Contact client within 24 hours"],
                       "flags": flags or [], "confidence": conf, **extra})


def client(primary, fallback=None, **kw):
    fallback = fallback or Scripted("orca-fallback", [])
    return LLMClient(primary, fallback, backoff_base_s=0, **kw)
