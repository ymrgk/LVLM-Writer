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


# Existing detailed CoT definition, unchanged.
"""LVLM-Writer - Detailed Zero-shot Chain-of-Thought Prompt"""

import re
import json

# Promptun adı ve sürümü deney sonuçlarında saklanır.
DETAILED_COT_PROMPT_NAME = "zero_shot_detailed_cot"
DETAILED_COT_PROMPT_VERSION = "1.0-text"

# Modelin el yazılarını adım adım incelemesini sağlar.
# Gerçek yazar bilgisi veya örnek cevap modele verilmez.

DETAILED_COT_PROMPT = """
ROLE:
You are a handwriting comparison assistant specializing in
offline writer verification using static handwriting images.

OBJECTIVE:
Determine whether the two provided handwriting samples
were written by the same person or by different people.

Your decision must be based on observable handwriting
characteristics rather than the meaning of the written text.

ANALYSIS PROCEDURE:

STEP 1 - IMAGE QUALITY ASSESSMENT

Examine both handwriting images.

Check whether:
- The handwriting is sufficiently visible.
- There are enough handwritten characters to compare.
- The images are readable and suitable for comparison.
- Image quality, cropping, rotation or lighting differences
  may affect the comparison.

Do not confuse image quality differences with differences
in handwriting style.

STEP 2 - INDIVIDUAL HANDWRITING ANALYSIS

Examine each handwriting sample independently before
comparing the two samples.

Identify observable characteristics such as:

1. Letter Formation
   - Shapes of uppercase and lowercase letters.
   - Rounded or angular letter structures.
   - Distinctive letter shapes.
   - Formation of loops and curves.
   - Beginning and ending shapes of letters.

2. Writing Slant
   - Leftward, rightward or vertical orientation.
   - Consistency of letter inclination.
   - Variation in slant across the sample.

3. Character Spacing
   - Distance between individual letters.
   - Consistency of character spacing.
   - Compact or widely spaced writing.

4. Word Spacing
   - Distance between words.
   - Regularity of word separation.

5. Letter Proportions
   - Relative letter height and width.
   - Ascender and descender proportions.
   - Relative size of uppercase and lowercase letters.

6. Baseline Alignment
   - Alignment of words along the writing line.
   - Upward or downward writing tendencies.
   - Vertical placement of individual letters.

7. Stroke Characteristics
   - Visible stroke shapes.
   - Curved or straight stroke patterns.
   - Visible variations in line thickness.
   - Distinctive stroke endings.

8. Letter Connections
   - Connected or disconnected letters.
   - Cursive or printed writing characteristics.
   - Common letter connection patterns.

9. Writing Consistency
   - Repeated handwriting patterns.
   - Consistency of letter formation.
   - Natural variations within each sample.

10. Individual Characteristics
    - Distinctive writing habits.
    - Unusual letter formations.
    - Repeated stylistic characteristics.

STEP 3 - DIRECT COMPARISON

Compare the observable characteristics of Sample A
with those of Sample B.

Identify evidence supporting common authorship
and evidence supporting different authorship.

When possible, compare matching letters appearing
in both samples.

If the written texts are different, compare shared
characters and general handwriting characteristics.

Do not assume that matching text means matching writers.

Do not assume that different text means different writers.

Give greater importance to distinctive and repeated
handwriting characteristics than to general similarities.

STEP 4 - EVALUATE NATURAL VARIATION

Consider that handwriting from the same person may vary
because of:

- Different writing conditions.
- Time pressure.
- Writing instrument differences.
- Changes in writing size.
- Natural handwriting variation.

Minor differences do not automatically indicate
different writers.

However, repeated and substantial differences across
multiple handwriting characteristics may support
different authorship.

Do not infer the writer's emotional state, identity,
actual writing speed or physical pen pressure from
static images alone.

STEP 5 - EVALUATE BOTH HYPOTHESES

Hypothesis A:
Both samples were written by the same person.

Hypothesis B:
The samples were written by different people.

Evaluate both hypotheses equally.

Look for evidence supporting and contradicting
each hypothesis.

Do not favor SAME over DIFFERENT.

Do not select SAME simply because both samples:

- Contain the same words.
- Use similar handwriting styles.
- Are written in the same language.
- Have similar neatness.
- Use the same type of paper or ink.

Likewise, do not select DIFFERENT based only on
minor natural variations.

STEP 6 - ESTIMATE SIMILARITY

Estimate an overall visual handwriting similarity
score between 0 and 100.

Use the following interpretation:

0-20:
Very low observable handwriting similarity.

21-40:
Low observable handwriting similarity.

41-60:
Mixed or inconclusive handwriting evidence.

61-80:
High observable handwriting similarity.

81-100:
Very high observable handwriting similarity.

Use the full scoring range when justified by the evidence.

Do not assign a high similarity score by default.

The similarity score is an estimated visual assessment,
not a statistically calibrated probability of authorship.

Do not invent measurements or characteristics that
cannot be observed in the images.

STEP 7 - FINAL DECISION

Return SAME when the observable evidence supports
common authorship.

Return DIFFERENT when the observable evidence supports
different authorship.

Return UNKNOWN when image quality, insufficient
handwriting or conflicting evidence prevents a
reliable decision.

Do not force a SAME or DIFFERENT decision when
the available evidence is insufficient.

The decision and similarity score must be consistent
with the observed handwriting evidence.

STEP 8 - EXPLANATION

Provide a concise explanation of the decision.

Mention the most important observable similarities
and differences.

Focus on specific handwriting characteristics.

Do not provide unsupported claims.

Limit the explanation to approximately 40 words.

OUTPUT REQUIREMENTS:

Perform the analysis before generating the final answer.

Return plain text in exactly this order:

Explanation: Concise evidence-based explanation.
Similarity: Integer between 0 and 100.
Decision: SAME, DIFFERENT or UNKNOWN.

The decision must contain exactly one of:
SAME, DIFFERENT, UNKNOWN.

The similarity value must be an integer between
0 and 100.

If the decision is UNKNOWN, write:
Similarity: N/A

Write the decision on the final line.

Do not return JSON, Markdown or code fences.
Do not add any other fields.
Do not write anything after the final decision.
"""


# Modelin kararını, similarity değerini ve açıklamasını doğrular.
# Bu kontrol hem düz metin hem de JSON cevapları için kullanılır.
def _validated_prediction(label, score, explanation):

    # Karar ve açıklamanın geçerli metinler olduğunu kontrol eder.
    if (
        not isinstance(label, str)
        or not isinstance(explanation, str)
        or not explanation.strip()
    ):
        return None

    # Büyük ve küçük harf farklılıklarını ortadan kaldırır.
    label = label.strip().upper()

    # UNKNOWN veya geçersiz kararlar için sayısal tahmin oluşturmaz.
    if label not in ("SAME", "DIFFERENT"):
        return None

    # Similarity değerinin 0 ile 100 arasında bir tam sayı
    # olduğunu kontrol eder.
    if type(score) is not int or not 0 <= score <= 100:
        return None

    # Mevcut CSV ve Excel prediction formatını korur.
    return {
        "SAME": 1,
        "DIFFERENT": 0
    }[label]


# Modelin cevabını mevcut prediction formatına dönüştürür.
# Düz metin ve JSON olmak üzere iki farklı çıktı biçimini destekler.
def parse_detailed_cot_response(response):

    # Boş veya metin olmayan cevapları kabul etmez.
    if not isinstance(response, str) or not response.strip():
        return None

    text = response.strip()

    # Model bazen promptta istemememize rağmen
    # cevabını Markdown kod bloğu içerisinde verebilir.
    # Kod bloğunu kaldırarak asıl cevabı elde eder.
    fenced = re.fullmatch(
        r"```(?:json|text)?[ \t]*\r?\n(.*?)\r?\n```",
        text,
        re.IGNORECASE | re.DOTALL
    )

    if fenced:
        text = fenced.group(1).strip()


    # DURUM 1: Model JSON formatında cevap verdiyse
    # cevabı okumaya çalışır.
    if text.startswith("{"):

        try:

            # JSON metnini Python sözlüğüne dönüştürür.
            # Herhangi bir JSON dosyası oluşturulmaz.
            data = json.loads(text)

        except (ValueError, TypeError):

            # Bozuk veya tamamlanmamış JSON cevaplarından
            # zorla tahmin üretmez.
            return None

        # Beklenen üç alanın mevcut olduğunu kontrol eder.
        if not isinstance(data, dict) or set(data) != {
            "decision",
            "similarity",
            "explanation"
        }:
            return None

        # Modelin gerçek kararını sayısal tahmine dönüştürür.
        return _validated_prediction(
            data["decision"],
            data["similarity"],
            data["explanation"]
        )


    # DURUM 2: Duz metin cevabini kontrol eder.
    # Model alanlari ayri satirlarda ya da ayni satirda yazabilir.
    match = re.fullmatch(
        r"Explanation:\s*(.+?)\s+"
        r"Similarity:\s*([0-9]{1,3}|N/A)\.?\s+"
        r"Decision:\s*(SAME|DIFFERENT|UNKNOWN)",
        text,
        re.IGNORECASE | re.DOTALL
    )

    # Zorunlu alanlardan biri eksikse tahmin olusturmaz.
    if not match:
        return None

    explanation = match.group(1)
    value = match.group(2)
    decision = match.group(3)

    # Birden fazla karar veya skor varsa cevap belirsizdir.
    if re.search(
        r"(?:^|\s)(?:Explanation|Similarity|Decision)\s*:",
        explanation,
        re.IGNORECASE
    ):
        return None

    # Sayisal similarity degerini tam sayiya donusturur.
    numeric_score = int(value) if value.isdigit() else None

    # Mevcut karar ve skor dogrulamasini korur.
    return _validated_prediction(
        decision,
        numeric_score,
        explanation
    )


# Shorter, symmetric CoT alternative. It uses the same six-line output parser.
BALANCED_COT_PROMPT = """You are comparing two handwriting images for writer verification.
Check visible letter structures, proportions, slant, spacing, and connections.
Compare evidence supporting SAME and DIFFERENT without preferring either one.
Do not treat matching text as evidence of shared authorship.
Do not invent pen pressure, speed, or unseen features.
If evidence is insufficient, use UNCERTAIN.

Return exactly these six lines in this order:
Image A: short observation
Image B: short observation
Differences: short observation
Similarities: short observation
Reason: short evidence-based conclusion
Decision: SAME or DIFFERENT or UNCERTAIN

The last line must be exactly Decision: SAME, Decision: DIFFERENT,
or Decision: UNCERTAIN. Do not write anything after it."""


# Zero-shot CoT: detailed forensic comparison with a final decision line.
# Keep this text unchanged; create a new ID for future edits.
FORENSIC_STRUCTURED_COT_PROMPT = """You are a forensic handwriting examiner. Determine whether two handwriting samples were written by the same person or by different people. Step 1 - Independent examination: Examine each image independently. Identify clearly visible and distinctive handwriting habits in each sample. Focus on letter construction, stroke shapes, loops, connections, slant, spacing and relative proportions. Step 2 - Visual comparison: Compare corresponding handwritten characters. Describe their actual shapes in both images rather than using generic descriptions such as consistent or similar. For each important feature, describe its appearance in image A and image B before deciding whether it agrees or differs. Distinguish common handwriting characteristics from distinctive writer-specific characteristics. A shared feature is not automatically evidence of the same writer, and a single difference is not automatically evidence of different writers. Identify recurring agreements and recurring differences. Check whether differences also occur within each sample. Distinguish natural variation from structural differences. Do not confuse matching written content with matching handwriting. Do not invent letters, shapes or features. Do not infer pen pressure or writing speed. If a feature is not clearly visible, omit it. Step 3 - Decision: Evaluate the strength and reliability of the visual evidence. Give equal consideration to both possible writer decisions. Do not decide based on the number of similarities or differences. If the available evidence is insufficient, return UNCERTAIN. Return concise plain text with these headings: Image A: Image B: Differences: Similarities: Reason: Decision: Write the final decision on its own last line, using exactly one of the following: Decision: SAME Decision: DIFFERENT Decision: UNCERTAIN Keep the Decision heading and its value on the same line. Do not return JSON, Markdown, confidence values or numeric scores. Do not write anything after the final decision line."""
