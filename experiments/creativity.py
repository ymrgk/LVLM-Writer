"""LVLM-Writer - Additional Creativity Analysis

Generates similarity scores and AI explanations without
modifying the original verification decision.
"""

import json
import re
import time

from pathlib import Path
from models.image_processing import prepare_image

from models.lmstudio import (
    PROMPT_OPTIONS,
    MODEL_IDS,
    api,
    image_payload,
)


# Ek analiz icin kullanilan ortak prompt.
# Mevcut prompting stratejileri degistirilmez.
CREATIVITY_PROMPT = """
Compare the two handwriting images based on observable
handwriting characteristics.

Focus on:
- Letter formation
- Writing slant
- Character spacing
- Word spacing
- Baseline alignment
- Stroke characteristics
- Overall writing style

Do not determine authorship solely from spelling,
punctuation or textual content.

Estimate the overall handwriting similarity using
the following scale:

0-20: Very low similarity
21-40: Low similarity
41-60: Moderate similarity
61-80: High similarity
81-100: Very high similarity

Ensure that the similarity score is reasonably
consistent with your verification decision.

A DIFFERENT decision should generally correspond
to a lower similarity score.

A SAME decision should generally correspond
to a higher similarity score.

However, do not artificially adjust the score
just to match the decision.

Base the score on observable visual evidence.
Do not invent handwriting characteristics.

If the images cannot be reliably compared,
return UNKNOWN and use null for the similarity score.

Provide a concise explanation of your observations.

Return only a JSON object in this format:

{
    "decision": "SAME or DIFFERENT or UNKNOWN",
    "similarity_score": 0,
    "explanation": "Your explanation"
}

The similarity score must be an integer between
0 and 100, or null if unavailable.
The example value is only a placeholder.
"""


# Ek analiz bilgileri orijinal prediction kaydindan
# ayri sutunlarda tutulur.
ANALYSIS_COLUMNS = [
    "analysis_source",
    "analysis_response",
    "analysis_prediction",
    "analysis_status",
    "analysis_duration_seconds",
    "analysis_error",
]


# Bos analiz kaydi olusturur.
def empty_analysis():

    return {
        column: ""
        for column in ANALYSIS_COLUMNS
    }


# Detailed CoT stratejisinin mevcut anahtarini bulur.
def get_detailed_prompt_key():

    for key, label in PROMPT_OPTIONS.items():

        if "detailed" in f"{key} {label}".lower():

            return key

    raise RuntimeError(
        "Detailed CoT is not available"
    )


# Model kararini sayisal etikete cevirir.
def normalize_decision(value):

    if value is None:

        return None

    value = str(value).strip().upper()

    value = value.strip(" .")

    if value in ("SAME", "SAME WRITER"):

        return 1

    if value in (
        "DIFFERENT",
        "DIFFERENT WRITER",
        "DIFFERENT WRITERS"
    ):

        return 0

    return None


# Model cevabindan karari okur.
# Hem JSON hem normal metin desteklenir.
def parse_analysis_decision(response):

    if not response:

        return None

    text = str(response).strip()

    # Markdown code fence temizlenir.
    text = re.sub(
        r"^```(?:json|text)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    # JSON cevabi kontrol edilir.
    try:

        data = json.loads(text)

        if isinstance(data, dict):

            return normalize_decision(
                data.get("decision")
            )

    except (ValueError, TypeError):

        pass

    # Normal metin cevabi kontrol edilir.
    text = text.replace("**", "")

    matches = re.findall(

        r"^\s*Decision\s*:\s*([^\r\n]+)",

        text,

        flags=re.IGNORECASE | re.MULTILINE

    )

    if matches:

        return normalize_decision(
            matches[-1]
        )

    return None


# =========================================================
# LM STUDIO ANALYSIS
# =========================================================

# Verification ile ayni goruntu hazirlama fonksiyonunu kullanir.
# Orijinal dosyayi degistirmez; EXIF yonunu duzeltir ve PNG uretir.
def encode_image(image_path):

    return image_payload(Path(image_path))["image_url"]["url"]


# Qwen2.5 veya Qwen3.5 modeline ek analiz istegi gonderir.
def run_lmstudio_analysis(
    model_id,
    first_image,
    second_image
):

    # Qwen3.5 icin verification ile ayni genis token sinirini kullanir.
    # Qwen2.5 icin mevcut sinir korunur.
    max_tokens = 4096 if model_id == MODEL_IDS["qwen35"] else 2048

    payload = {

        "model": model_id,

        "messages": [

            {
                "role": "user",

                "content": [

                    {
                        "type": "text",
                        "text": CREATIVITY_PROMPT
                    },

                    {
                        "type": "image_url",

                        "image_url": {
                            "url": encode_image(
                                first_image
                            )
                        }
                    },

                    {
                        "type": "image_url",

                        "image_url": {
                            "url": encode_image(
                                second_image
                            )
                        }
                    }

                ]
            }

        ],

        "temperature": 0.0,

        "max_tokens": max_tokens,

        "stream": False,

    }

    # Verification ile ayni yerel API baglantisini kullanir.
    # API anahtari ve timeout ayari da ortak fonksiyondan gelir.
    data = api("chat/completions", payload)

    # Sunucunun istenen modeli kullandigini kontrol eder.
    if data.get("model") != model_id:

        raise RuntimeError(
            "Unexpected LM Studio model"
        )

    choices = data.get("choices", [])

    if not choices:

        raise RuntimeError(
            "Model returned no analysis"
        )

    choice = choices[0]
    message = choice.get("message") or {}
    raw_response = message.get("content", "")
    finish_reason = choice.get("finish_reason")

    # Qwen3.5 ek analizinde de token kullanimini kontrol eder.
    # Goruntuler ve modelin dusunme metni yazdirilmaz.
    if model_id == MODEL_IDS["qwen35"]:
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning = message.get("reasoning_content") or message.get("reasoning")

        print(
            f"[LM Studio] model={model_id}, phase=creativity, "
            f"finish_reason={finish_reason}, "
            f"max_tokens={max_tokens}, "
            f"completion_tokens={usage.get('completion_tokens')}, "
            f"reasoning_tokens={details.get('reasoning_tokens')}, "
            f"has_reasoning={bool(reasoning)}, "
            f"content_chars={len(raw_response.strip()) if isinstance(raw_response, str) else 0}",
            flush=True
        )

    # Yarim kalan model cevaplari kullanilmaz.
    if finish_reason != "stop":

        raise RuntimeError(
            f"Model analysis was incomplete (finish_reason={finish_reason})"
        )

    if (
        not isinstance(raw_response, str)
        or not raw_response.strip()
    ):

        raise RuntimeError(
            "Model returned an empty analysis"
        )

    return raw_response


# =========================================================
# MLX ANALYSIS
# =========================================================

# Mac bilgisayarda mevcut Qwen modelini tekrar kullanir.
def run_mlx_analysis(
    base_verifier,
    first_image,
    second_image
):

    if base_verifier is None:

        raise RuntimeError(
            "MLX verifier is not available"
        )

    from mlx_vlm import generate

    from mlx_vlm.prompt_utils import (
        apply_chat_template
    )

    # Model zaten yukluyse tekrar yuklenmez.
    base_verifier.load_model()

    images = [
        prepare_image(first_image),
        prepare_image(second_image)
    ]

    formatted_prompt = apply_chat_template(

        base_verifier.processor,

        base_verifier.config,

        CREATIVITY_PROMPT,

        num_images=2

    )

    output = generate(

        base_verifier.model,

        base_verifier.processor,

        formatted_prompt,

        images,

        max_tokens=2048,

        temperature=0.0,

        verbose=False

    )

    raw_response = (

        output.text

        if hasattr(output, "text")

        else str(output)

    )

    if not raw_response.strip():

        raise RuntimeError(
            "Model returned an empty analysis"
        )

    return raw_response


# =========================================================
# COLLECT EXTRA ANALYSIS
# =========================================================

# Orijinal prediction'i degistirmeden
# similarity score ve explanation uretir.
def collect_extra_analysis(

    model_choice,

    prompt_choice,

    model_id,

    base_verifier,

    first_image,

    second_image,

    original_prediction,

):

    data = empty_analysis()

    # Gecersiz original prediction icin
    # ek analiz baslatilmaz.
    if original_prediction not in (0, 1):

        data["analysis_status"] = "skipped"

        return data

    start_time = time.perf_counter()

    try:

        detailed_key = get_detailed_prompt_key()

        # Detailed CoT zaten similarity score ve
        # explanation urettigi icin tekrar calistirilmaz.
        if prompt_choice == detailed_key:

            data["analysis_source"] = "original"

            data["analysis_status"] = (
                "original_response"
            )

            return data

        # Standard Zero-shot ve Zero-shot CoT icin
        # bagimsiz creativity analizi yapilir.
        data["analysis_source"] = "supplementary"

        # -------------------------------------------------
        # MODEL SELECTION
        # -------------------------------------------------

        if model_choice == "qwen":

            raw_response = run_mlx_analysis(

                base_verifier,

                first_image,

                second_image

            )

        else:

            raw_response = run_lmstudio_analysis(

                model_id,

                first_image,

                second_image

            )

        # Modelin gercek cevabi saklanir.
        data["analysis_response"] = raw_response

        analysis_prediction = (
            parse_analysis_decision(
                raw_response
            )
        )

        # -------------------------------------------------
        # ANALYSIS STATUS
        # -------------------------------------------------

        if analysis_prediction in (0, 1):

            data["analysis_prediction"] = (
                analysis_prediction
            )

            if analysis_prediction == original_prediction:

                data["analysis_status"] = (
                    "completed"
                )

            else:

                # Karar uyusmazligi saklanir ancak
                # orijinal prediction degistirilmez.
                data["analysis_status"] = (
                    "decision_disagreement"
                )

        else:

            data["analysis_status"] = "unparsed"

    except Exception as error:

        # Ek analizdeki hata verification sonucunu etkilemez.
        data["analysis_status"] = "error"

        data["analysis_error"] = (

            f"{type(error).__name__}: {error}"

        )

    finally:

        data["analysis_duration_seconds"] = round(

            time.perf_counter() - start_time,

            3

        )

    return data


# =========================================================
# REPORT COMPATIBILITY
# =========================================================

# Eski rapor fonksiyonlariyla uyumluluk saglar.
def get_report_response(row):

    if (

        row.get("analysis_source") == "supplementary"

        and row.get("analysis_status") in (
            "completed",
            "decision_disagreement"
        )

        and row.get("analysis_response")

    ):

        return row["analysis_response"]

    return row.get(
        "raw_response",
        ""
    )
