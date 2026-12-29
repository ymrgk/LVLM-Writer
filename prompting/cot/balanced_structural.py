"""One-pass comparison of structural habits and natural writing variation."""

BALANCED_STRUCTURAL_ID = "COT-ZS-007"

BALANCED_STRUCTURAL_PROMPT = """Compare the handwriting in the first image (A) and second image (B) to decide whether the writers are the same or different people. They may have copied the same text, which is not evidence of identity.

Compare actual visible constructions of comparable letters or strokes. Look for repeated habits in each sample and compare them across the samples. Consider shape, joins, proportions and placement together. Check variation within each image: a writer may form the same letter in more than one way, and spacing, size and slant can vary naturally.
A local change in one letter is not enough to establish different writers. Look for recurring, incompatible structural habits that cannot be explained by that natural variation. Conversely, shared text, ordinary shapes or merely a lack of differences are not evidence of the same writer. Use distinctive agreements and reliable disagreements equally. Do not invent features or name a letter that is not legible.

Select the better-supported writer decision from the visible comparison. Use UNCERTAIN only if an image lacks usable handwriting or the evidence genuinely cannot support either conclusion. Decide from the observed features, not from a number.

Use exactly three short lines. Give one concrete comparison and the basis for the decision in at most 35 words. For ANY SAME or DIFFERENT decision, return an actual integer from 0 to 100 for visual similarity (0 = no meaningful visual similarity, 100 = extremely similar). This is a descriptive estimate, not confidence or a probability. Only an UNCERTAIN decision may have a missing score.

Reason: <brief comparison and basis for decision>
Similarity score: <integer>
Decision: <SAME, DIFFERENT or UNCERTAIN>

No additional text."""
