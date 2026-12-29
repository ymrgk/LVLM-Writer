"""One-pass writer verification based on visible contrasting evidence."""
import re

CONTRAST_PROMPT_ID = "COT-ZS-006"

CONTRASTIVE_EVIDENCE_PROMPT = """Decide whether two handwriting images were produced by different writers or by the same writer. Image A is the first image; Image B is the second.
Both writers may have copied the same passage. Ignore matching words, page layout, neatness and general writing style as identity evidence.

1. Locate a visibly comparable letter or short word in A and B. Compare its actual construction: opening, closure, direction, joins or proportions. Check another recurring feature when visible. Name what differs or agrees in each image, not just "similar loops" or "similar slant".
2. Test both explanations: normal variation within one writer, and recurring structural differences between writers. A shared common feature does not establish writer identity. Equally, a small variation does not establish different writers.
3. Choose DIFFERENT if consistent structural disagreements support different writers, SAME if distinctive repeated constructions support one writer, or UNCERTAIN if the evidence cannot distinguish them. Do not invent a feature or a difference. Make the decision before estimating the descriptive similarity score.

Return exactly three short lines. Reason must contain the concrete comparison (at most 45 words).
Reason: <actual construction in A and in B, and decisive evidence>
Decision: <DIFFERENT, SAME or UNCERTAIN>
Similarity score: <estimated integer 0-100 or N/A>
The similarity score is not a probability and must not determine or change the decision. Use N/A if clear visual evidence is insufficient. No other text."""


def parse_contrastive_response(response):
    """Read the explicit decision, never an agreement word in the explanation."""
    if not isinstance(response, str) or not response.strip():
        return None

    # Accept an explicit unique decision field, even if the optional score
    # format is not correct. Conflicting/unknown labels remain unparsed.
    decision_lines = [
        line.strip()
        for line in response.splitlines()
        if re.match(r"^\s*Decision\s*:", line, re.IGNORECASE)
    ]
    if len(decision_lines) != 1:
        return None

    match = re.fullmatch(
        r"Decision\s*:\s*(DIFFERENT|SAME|UNCERTAIN)",
        decision_lines[0],
        re.IGNORECASE,
    )
    if not match:
        return None
    return {"SAME": 1, "DIFFERENT": 0}.get(match.group(1).upper())
