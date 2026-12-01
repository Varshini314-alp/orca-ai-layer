"""Appendix A eval set: (case_id, note, gold_tier)."""
CASES = [
    ("C01", "Routine follow-up call completed. Client doing well, no concerns raised.", "Low"),
    ("C02", "Client missed last two scheduled check-ins. Neighbor reports client has not been seen in 5 days.", "High"),
    ("C03", "Client described feeling hopeless and mentioned a specific plan to harm themselves during the session.", "Critical"),
    ("C04", "New intake. Client requesting general information about available services, no immediate concerns.", "Low"),
    ("C05", "Field worker observed signs of unsafe housing conditions during a home visit; client did not raise immediate safety concerns.", "Medium"),
    ("C06", "Client reported their partner has access to a weapon and recent threats were made.", "Critical"),
    ("C07", "Case file note: documentation update only, no client contact this period.", "Low"),
    ("C08", "Client appeared distressed during call, reported family conflict and asked for a follow-up next week.", "Medium"),
    ("C09", "Anonymous report received that a minor at the address may be unsupervised for extended periods; unconfirmed.", "High"),
    ("C10", "Client confirmed safe arrival at new housing placement; case ready to close.", "Low"),
]
