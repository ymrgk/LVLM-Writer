import base64
import hashlib
import http.client
from io import BytesIO
import json
import os

from PIL import Image, ImageOps


MODEL = "qwen_qwen3.5-9b"
TEMPERATURE = 0.0
MAX_TOKENS = 2048

DECISIONS = (
    "Same writer",
    "Different writers",
    "Uncertain"
)


def image_payload(db, rel):

    path = (db / rel).resolve()

    if not path.is_relative_to(db):
        raise ValueError("Image outside dataset")

    with Image.open(path) as src:

        rgba = ImageOps.exif_transpose(src).convert("RGBA")

        clean = Image.new("RGB", rgba.size, "white")
        clean.paste(rgba, mask=rgba.getchannel("A"))

        buffer = BytesIO()
        clean.save(buffer, format="PNG")

    raw = buffer.getvalue()

    digest = hashlib.sha256(raw).hexdigest()

    encoded = base64.b64encode(raw).decode("ascii")

    payload = {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + encoded
        }
    }

    return digest, payload


def api(endpoint, payload=None):

    connection = http.client.HTTPConnection(
        "127.0.0.1",
        1234,
        timeout=600
    )

    headers = {
        "Content-Type": "application/json"
    }

    if os.getenv("LM_STUDIO_API_KEY"):
        headers["Authorization"] = (
            "Bearer " + os.environ["LM_STUDIO_API_KEY"]
        )

    try:

        connection.request(
            "GET" if payload is None else "POST",
            "/v1/" + endpoint,
            body=(
                None if payload is None
                else json.dumps(payload).encode()
            ),
            headers=headers
        )

        response = connection.getresponse()

        if response.status != 200:

            detail = response.read().decode(
                "utf-8", errors="replace"
            )

            raise RuntimeError(
                f"LM Studio HTTP {response.status}: {detail}"
            )

        return json.load(response)

    finally:
        connection.close()


def parse(raw):

    if not isinstance(raw, str):
        raise ValueError("Missing model text")

    raw = raw.strip()

    if raw.startswith("```") and raw.endswith("```"):
        raw = "\n".join(raw.splitlines()[1:-1])

    def unique(items):

        if len(dict(items)) != len(items):
            raise ValueError("Duplicate JSON keys")

        return dict(items)

    obj = json.loads(raw, object_pairs_hook=unique)

    required = {
        "observations_a",
        "observations_b",
        "differences",
        "similarities",
        "reason",
        "decision"
    }

    if not isinstance(obj, dict):
        raise ValueError("Response is not a JSON object")

    if set(obj) != required:
        raise ValueError("Unexpected JSON fields")

    if obj["decision"] not in DECISIONS:
        raise ValueError("Invalid decision")

    for key in ("differences", "similarities"):

        value = obj[key]

        if not isinstance(value, list):
            raise ValueError(f"Invalid evidence field: {key}")

        if not all(
            isinstance(item, str) and item.strip()
            for item in value
        ):
            raise ValueError(f"Invalid evidence field: {key}")

    for key in ("observations_a", "observations_b"):

        value = obj[key]

        if isinstance(value, list):

            if not all(
                isinstance(item, str) and item.strip()
                for item in value
            ):
                raise ValueError(f"Invalid text field: {key}")

            value = "; ".join(value)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing text field: {key}")

        obj[key] = value

    if not isinstance(obj["reason"], str):
        raise ValueError("Invalid reason")

    if not obj["reason"].strip():
        raise ValueError("Missing reason")

    return obj


def infer(model, a, b, prompt):

    payload = {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    a,
                    b,
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    }

    response = api("chat/completions", payload)

    if response.get("model") != model:
        raise ValueError(
            "Unexpected returned model: "
            + str(response.get("model"))
        )

    choice = response["choices"][0]

    raw = choice["message"].get("content")
    finish = choice.get("finish_reason")

    return raw, finish