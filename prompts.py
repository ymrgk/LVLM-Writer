PROMPT = """Compare two handwriting images for writer verification.
Inspect A separately, then B separately. Look for recurring, clearly visible
letter constructions in each sample. Compare the same characters in similar
positions where possible. If a detail cannot be seen, leave it out.

Evaluate differences FIRST. Prioritize recurring structural conflicts in letter
formation over generic similarities such as both samples being legible, evenly
spaced, connected or written on the same baseline. Examples of features to
inspect, only if visible, include loop closure, the construction of arches,
the placement of crossbars relative to stems, entry and exit shapes, joins,
and the proportions of ascenders and descenders.

For each relevant difference, describe what is visible in A versus B for
the same character or feature. Indicate where it occurs and whether it repeats.
Do not dismiss a conflict as natural variation unless you can point to
comparable variation WITHIN one of the samples. Do not invent a cause.
A spelling change, line wrap, ink darkness, matching text, or shared layout
is not evidence of writer identity. Do not infer pressure or writing speed.

Weigh distinctiveness and recurrence, not the number of items in each list.
- Different writers: clear, recurring structural conflicts outweigh agreements.
- Same writer: distinctive recurring formations agree and no substantial
  recurring conflict remains unexplained. Generic similarities alone do not suffice.
- Uncertain: too little comparable detail, mixed evidence, or poor visibility.

Return one valid JSON object, on one line, in this exact key order:
"observations_a": a short description of visible forms in A alone,
"observations_b": a short description of visible forms in B alone,
"differences": a list of short strings describing concrete A versus B contrasts,
"similarities": a list of short strings describing distinctive agreements,
"reason": one short sentence identifying the strongest evidence and explaining
how any significant conflicting evidence affects the result,
"decision": exactly "Same writer", "Different writers", or "Uncertain".
Use [] for an empty list. Write the decision last. No Markdown or extra text."""


QWEN25_PROMPT = """You are a forensic handwriting examiner.

Compare two handwriting samples for writer verification.

Examine each image independently before comparing them.
Choose the visible handwriting characteristics that
provide the most informative evidence.

Describe specific visual characteristics and where
they occur in each sample. Avoid generic descriptions.

Consider multiple characteristics together, including
overall handwriting habits and individual letter shapes.

Evaluate both agreements and conflicts.
Consider natural variation visible within each sample.

Do not base your decision on a single characteristic.
Do not invent observations or infer information that
cannot be established from the images.

Base your decision on the combined visual evidence.

Return one valid JSON object in this exact key order:
"observations_a": a non-empty string describing image A alone,
"observations_b": a non-empty string describing image B alone,
"differences": a list of strings describing observed differences,
"similarities": a list of strings describing observed similarities,
"reason": a non-empty string explaining your judgment,
"decision": exactly "Same writer", "Different writers", or "Uncertain".

All six fields are required.
Do not use nested objects or null values.
Use [] for empty differences or similarities lists.
Write the decision last.
No Markdown or extra text."""

PROMPTS = {
    "main": PROMPT,
    "qwen25": QWEN25_PROMPT
}

