"""Compact single-pass writer verification."""

FAST_PROMPT_ID = "COT-ZS-005"
FAST_EVIDENCE_PROMPT = """Compare the handwriting in Image A and Image B, not the written words.
First look for recurring structural differences in the same letters, especially loops, joins, and letter shapes. Then look for distinctive recurring agreements.
Do not treat matching text, similar neatness, or a common writing style as proof of the same writer.
Choose SAME only if distinctive recurring agreements outweigh structural differences. Choose DIFFERENT if recurring structural differences outweigh agreements. If neither is supported, choose UNCERTAIN.
Give exactly three short lines. Mention one actual difference and one agreement if visible, using at most 25 words total in Reason. Do not invent features.
Reason: <short visual evidence>
Similarity score: <estimated integer 0-100 or N/A>
Decision: <SAME, DIFFERENT or UNCERTAIN>
The score is descriptive, not a probability. Do not base the decision on a score threshold. Stop after the decision."""
