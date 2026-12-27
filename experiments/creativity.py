
"""LVLM-Writer - Additional Creativity Analysis

Generates similarity scores and AI explanations without
modifying the original verification decision.
"""

import base64
import http.client
import json
import mimetypes
import re
import time

from pathlib import Path

from models.lmstudio import PROMPT_OPTIONS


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

# Goruntuyu LM Studio'nun kabul ettigi
# yerel Base64 formatina cevirir.
def encode_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            "Handwriting image not found"
        )

    mime_type, _ = mimetypes.guess_type(
        str(image_path)
    )

    if mime_type not in (
        "image/jpeg",
        "image/png",
        "image/webp"
    ):

        raise ValueError(
            "Unsupported image format"
        )

    encoded = base64.b64encode(
        image_path.read_bytes()
    ).decode("ascii")

    return f"data:{mime_type};base64,{encoded}"


# Qwen2.5 veya Qwen3.5 modeline ek analiz istegi gonderir.
def run_lmstudio_analysis(
    model_id,
    first_image,
    second_image
):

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

        "max_tokens": 2048,

        "stream": False,

    }

    # Goruntuler sadece yerel LM Studio sunucusuna gider.
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        1234,
        timeout=300
    )

    try:

        connection.request(

            "POST",

            "/v1/chat/completions",

            body=json.dumps(payload).encode(
                "utf-8"
            ),

            headers={
                "Content-Type": "application/json"
            }

        )

        response = connection.getresponse()

        response_body = response.read().decode(
            "utf-8"
        )

        if response.status != 200:

            raise RuntimeError(
                f"LM Studio returned HTTP "
                f"{response.status}"
            )

        data = json.loads(response_body)

        # Sunucunun istenen modeli kullandigini kontrol eder.
        returned_model = data.get("model")

        if returned_model != model_id:

            raise RuntimeError(
                "Unexpected LM Studio model"
            )

        choices = data.get("choices", [])

        if not choices:

            raise RuntimeError(
                "Model returned no analysis"
            )

        choice = choices[0]

        # Yarim kalan model cevaplari kullanilmaz.
        if choice.get("finish_reason") != "stop":

            raise RuntimeError(
                "Model analysis was incomplete"
            )

        message = choice.get("message", {})

        raw_response = message.get("content", "")

        if (
            not isinstance(raw_response, str)
            or not raw_response.strip()
        ):

            raise RuntimeError(
                "Model returned an empty analysis"
            )

        return raw_response

    finally:

        connection.close()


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
        str(first_image),
        str(second_image)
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
