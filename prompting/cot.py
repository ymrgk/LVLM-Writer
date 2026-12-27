"""Zero-shot Chain-of-Thought Prompt"""

import re

# Yeni prompting stratejisinin adı ve sürümü
COT_PROMPT_NAME = "zero_shot_cot"
COT_PROMPT_VERSION = "1.1-text"

COT_PROMPT = """You are a forensic handwriting examiner.
Determine whether two handwriting samples were written
by the same person or by different people.

Step 1 - Independent examination:
Identify at most two distinctive, clearly visible handwriting
features in each image. Focus on letter formation, connections,
slant, spacing or proportions. Do not transcribe the text or
list individual letters one by one.

Step 2 - Visual comparison:
Compare matching visual features in both images.
Identify the strongest recurring similarity and difference.
Distinguish natural variation from structural differences.
Matching written content is not evidence of the same writer.
Do not invent features or infer pen pressure or writing speed.
If a feature is not clearly visible, omit it.

Step 3 - Decision:
Consider evidence for both SAME and DIFFERENT equally.
Focus on the strength of the evidence, not the number of features.
If the evidence is insufficient, return UNCERTAIN.

Use exactly six short lines with these headings, in this order:

Image A:
Image B:
Differences:
Similarities:
Reason:
Decision:

Use at most one short sentence (12 words) for each of the
first five lines. Do not repeat features or add extra details.
Keep the entire response under 75 words.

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
