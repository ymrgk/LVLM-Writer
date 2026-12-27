"""Zero-shot Chain-of-Thought Prompt"""

import re

# Yeni prompting stratejisinin adı ve sürümü
COT_PROMPT_NAME = "zero_shot_cot"
COT_PROMPT_VERSION = "1.0-text"

COT_PROMPT = """You are a forensic handwriting examiner.
Determine whether two handwriting samples were written
by the same person or by different people.

Step 1 - Independent examination:
Examine each image independently. Identify clearly visible
and distinctive handwriting habits in each sample.
Focus on letter construction, stroke shapes, loops,
connections, slant, spacing and relative proportions.

Step 2 - Visual comparison:
Compare corresponding handwritten characters.
Describe their actual shapes in both images rather than
using generic descriptions such as consistent or similar.

For each important feature, describe its appearance in
image A and image B before deciding whether it agrees
or differs.

Distinguish common handwriting characteristics from
distinctive writer-specific characteristics.

A shared feature is not automatically evidence of the
same writer, and a single difference is not automatically
evidence of different writers.

Identify recurring agreements and recurring differences.
Check whether differences also occur within each sample.
Distinguish natural variation from structural differences.

Do not confuse matching written content with matching
handwriting. Do not invent letters, shapes or features.
Do not infer pen pressure or writing speed.
If a feature is not clearly visible, omit it.

Step 3 - Decision:
Evaluate the strength and reliability of the visual evidence.
Give equal consideration to both possible writer decisions.
Do not decide based on the number of similarities or differences.
If the available evidence is insufficient, return UNCERTAIN.

Return concise plain text with these headings:

Image A:
Image B:
Differences:
Similarities:
Reason:
Decision:

Write the final decision on its own last line, using exactly
one of the following:

Decision: SAME
Decision: DIFFERENT
Decision: UNCERTAIN

Do not return JSON, Markdown, confidence values or numeric scores.
Do not write anything after the final decision line."""


# Modelin analiz metninden yalnızca son kararı alır.
def parse_cot_response(response):

    if not isinstance(response, str) or not response.strip():
        return None

    # Analizin içerisindeki SAME veya DIFFERENT kelimelerini
    # yanlışlıkla karar olarak almamak için son satıra bakıyoruz.
    last_line = response.strip().splitlines()[-1].strip()

    match = re.fullmatch(
        r"Decision:\s*(SAME|DIFFERENT|UNCERTAIN)",
        last_line,
        re.IGNORECASE
    )

    if not match:
        return None

    # Yağmur'un mevcut sayısal prediction formatını koruyoruz.
    return {
        "SAME": 1,
        "DIFFERENT": 0
    }.get(match.group(1).upper())