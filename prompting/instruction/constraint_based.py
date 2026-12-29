"""Constraint-based prompts for binary handwriting verification."""
from prompting.direct.zero_shot import parse_zero_shot_response

CONSTRAINT_ZERO_SHOT = (
    "Decide whether two handwriting images were written by the same person. "
    "Use ONLY observable handwriting characteristics: individual letter construction, "
    "joins, proportions, slant, and spacing. "
    "Rules: (1) The same text is NOT evidence of the same writer. "
    "(2) Similar neatness, language, or layout is NOT enough for SAME. "
    "(3) Repeated distinctive differences support DIFFERENT; "
    "minor natural variations do not automatically mean DIFFERENT. "
    "(4) Consider both classes fairly. "
    "Output exactly SAME or DIFFERENT; no explanation."
)
